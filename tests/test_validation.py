from unittest.mock import Mock

import pytest

from pr_regression import cli
from pr_regression.agents import Candidate
from pr_regression.models import RunResult
from pr_regression.report import Report
from pr_regression.source import RevisionPair


BROKEN = r'''import textwrap

def test_case(tmp_path):
    log = tmp_path / "calls.txt"
    脚本 = textwrap.dedent("""
        from pathlib import Path
        LOG = Path(__LOG__)

        def record(text):
            with LOG.open("a") as f:
                f.write(text + "\n")
    """)
    脚本 = 脚本.replace("__LOG__", repr(str(log)))
    path = tmp_path / "test_inner.py"
    path.write_text(脚本, encoding="utf-8")
    assert log.read_text() == "ok\n"
'''
FIXED = BROKEN.replace(r'text + "\n"', r'text + "\\n"')


@pytest.fixture
def verify(tmp_path, monkeypatch):
    """用固定双版本结果检查真实验证入口、报告序列化和执行边界。"""
    pair = RevisionPair("a", "b", tmp_path, tmp_path, "")
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    failed = RunResult(outcome="target_assertion_failed", duration_ms=2, detail="AssertionError")
    monkeypatch.setattr(cli, "run_pair", Mock(return_value=(passed, failed)))

    def run(source):
        """返回验证后序列化的候选证据，并确认未改动原始输入。"""
        test = dict(source=source, node_id="test_case.py::test_case", assertion_line=len(source.splitlines()))
        candidate = Candidate(path="a.py", line=1, expected="", suspected="", trigger="", test=test)
        report = Report(url="", mode="dual", image="frozen")
        report.candidates.append(cli._verify(candidate, pair, report))
        assert candidate.test.model_dump() == test
        return Report.model_validate_json(report.model_dump_json()).candidates[0]

    return run


def test_repair_and_audit(verify):
    """验证内层换行错误仅补一个反斜杠，报告保留两份源码并只调用一次双版执行。"""
    entry = verify(BROKEN)
    audit = entry.validation
    assert audit.outer_syntax_valid and audit.inner_syntax_valid is False
    assert audit.error_type == "IndentationError" and audit.repair_type == "newline_escape"
    assert audit.repair_attempted and audit.repair_applied and audit.revalidation_passed
    assert audit.original_source == BROKEN and audit.executed_source == entry.test.source == FIXED
    assert entry.test.assertion_line == len(BROKEN.splitlines())
    cli.run_pair.assert_called_once()
    assert cli.run_pair.call_args.args[2] == entry.test
    assert entry.status == "已复现"


@pytest.mark.parametrize("source, checked", [
    (FIXED, True),
    (BROKEN.replace('dedent("""', 'dedent(r"""'), True),
    (BROKEN.replace("repr(str(log))", "get_dynamic_code()"), None),
    (BROKEN.replace("test_inner.py", "payload.txt"), None),
    (BROKEN.replace("path.write_text", "脚本 = get_dynamic_code()\n    path.write_text"), None),
    (BROKEN.replace("path.write_text", "if flag:\n        脚本 = other()\n    path.write_text"), None),
])
def test_unchanged(verify, source, checked):
    """验证有效脚本、未知内容及非 Python 数据原样执行，不根据运行结果修复。"""
    entry = verify(source)
    assert entry.validation.inner_syntax_valid is checked
    assert not entry.validation.repair_attempted
    assert entry.validation.original_source == entry.validation.executed_source == source
    cli.run_pair.assert_called_once()


@pytest.mark.parametrize("source, outer", [
    ("def test_case(:\n    assert True", False),
    ('def test_case(tmp_path):\n    (tmp_path / "a.py").write_text("if :")\n    assert True', True),
    ('def test_case():\n    code = "x = VALUE"\n    Path("a.py").write_text(data=code.replace("VALUE", ":"))\n    assert True', True),
    (BROKEN.replace("assert log.read_text()", "assert 脚本"), True),
])
def test_block_invalid(verify, source, outer):
    """验证外层错误、不可修复的内层错误和共享输入均保留原文并停止执行。"""
    entry = verify(source)
    assert entry.status == "待验证" and entry.reason
    assert entry.validation.outer_syntax_valid is outer
    assert entry.validation.inner_syntax_valid is (False if outer else None)
    assert not entry.validation.repair_attempted
    assert entry.validation.original_source == source and entry.validation.executed_source is None
    cli.run_pair.assert_not_called()


@pytest.mark.parametrize("source", [
    BROKEN.replace("def record(text):", "def record(:"),
    BROKEN.replace("    assert", '    (tmp_path / "bad.py").write_text("def :")\n    assert'),
])
def test_failed_revalidation(verify, source):
    """验证修复后仍有任一语法错误时保留失败记录且不进入 Docker。"""
    entry = verify(source)
    assert entry.status == "待验证" and entry.before is entry.after is None
    audit = entry.validation
    assert audit.repair_attempted and not audit.repair_applied and audit.revalidation_passed is False
    assert audit.error_type == "IndentationError" and audit.repair_type == "newline_escape"
    assert audit.executed_source is None and entry.test.source == source
    cli.run_pair.assert_not_called()
