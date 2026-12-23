import json
import shutil
from unittest.mock import Mock

import pytest

from pr_regression import preflight
from pr_regression.models import RunResult


@pytest.mark.parametrize("record", [
    "",
    "PR_REGRESSION_ENV {}\n",
    "PR_REGRESSION_ENV invalid\n",
    "PR_REGRESSION_ENV {}\nPR_REGRESSION_ENV {}\n",
])
def test_invalid_environment_record(monkeypatch, tmp_path, record):
    """验证探针失败及缺失、畸形或重复的输出均按版本阻止模型调用。"""
    def run(*args, logs, **kwargs):
        """模拟旧版超时且新版 pytest 正常退出但没有唯一有效的环境记录。"""
        logs.update(before="", after=record)
        return (RunResult(outcome="unverified", duration_ms=10, detail="运行超时"),
                RunResult(outcome="pass", duration_ms=1, detail=""))

    monkeypatch.setattr(preflight, "run_pair", run)
    context = preflight.preflight(tmp_path, tmp_path, image="test")
    assert "旧版探针失败：运行超时" in context.errors
    assert len(context.errors) == 2 and context.errors[1].startswith("新版")


def test_preflight_uses_only_declared_fields(monkeypatch, tmp_path):
    """验证预检只转发约定的运行信息，排除原始日志、未知字段及本地警告。"""
    info = dict(python="3.11.18", pytest="8.4.2", import_roots=["/app", "/tests"],
                repository_tests="/app/tests", dependencies={"sqlparse": "0.5.3"},
                warnings=["local-warning"], errors=[], extra="internal-only")

    def run(*args, logs, **kwargs):
        """模拟容器在结构化标记前输出其他日志。"""
        log = "raw-output\nPR_REGRESSION_ENV " + json.dumps(info)
        logs.update(before=log, after=log)
        passed = RunResult(outcome="pass", duration_ms=1, detail="")
        return passed, passed

    runner = Mock(side_effect=run)
    monkeypatch.setattr(preflight, "run_pair", runner)
    context = preflight.preflight(tmp_path, tmp_path, image="test")
    runner.assert_called_once()
    assert not context.errors
    payload = context.test_input()
    assert payload["before"]["dependencies"] == {"sqlparse": "0.5.3"}
    assert payload["after"]["repository_tests"] == "/app/tests"
    assert not any(text in json.dumps(payload) for text in ("raw-output", "internal-only", "local-warning"))


@pytest.mark.skipif(shutil.which("docker") is None, reason="需要 Docker")
def test_docker_dependency_checks(tmp_path):
    """验证真实容器按 Linux 环境检查两版必需依赖，区分缺包、版本冲突及 Python 警告。"""
    before, after = tmp_path / "before", tmp_path / "after"
    (before / "tests").mkdir(parents=True)
    after.mkdir()
    # 旧版仅在 Windows 才需额外依赖，新版则声明 Linux 同样需要的缺失包。
    (before / "pyproject.toml").write_text(
        """[project]
requires-python = ">=900"
dependencies = ["pytest>=8", "pr-agent-never-installed; sys_platform == 'win32'"]
[project.optional-dependencies]
docs = ["missing-docs"]
""", encoding="utf-8")
    (after / "pyproject.toml").write_text(
        '[project]\ndependencies = ["pytest>=900", "pr-agent-never-installed"]\n', encoding="utf-8")
    context = preflight.preflight(before, after, image="pr-regression-test")
    assert context.before.repository_tests == "/app/tests" and context.after.repository_tests is None
    assert context.before.warnings and not context.before.errors
    assert context.before.dependencies == {"pytest": context.before.pytest}
    assert "新版：缺少依赖 pr-agent-never-installed" in context.errors
    assert any("新版：pytest" in error and ">=900" in error for error in context.errors)
