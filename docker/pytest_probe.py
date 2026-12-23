import dis
import hashlib
import json
from pathlib import Path
import re
import sys

import pytest


class Probe:
    def __init__(self, node_id):
        self.node_id = node_id
        self.phases = []

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call):
        """记录阶段结果，并从异常栈提取测试调用行和可用于修复的有限信息。"""
        report = yield
        if item.nodeid != self.node_id:
            return report
        record = {"phase": report.when, "outcome": report.outcome}
        if call.excinfo is not None:
            error = call.excinfo
            frame = error.value.__traceback__
            test_frame = None
            while frame is not None:
                # 库内部抛错时，最深的测试文件栈帧才是应检查的调用位置。
                if Path(frame.tb_frame.f_code.co_filename).resolve() == Path(item.path).resolve():
                    record["test_line"] = frame.tb_lineno
                    test_frame = frame
                if frame.tb_next is None:
                    break
                frame = frame.tb_next
            if test_frame and test_frame.tb_next and test_frame.tb_frame.f_code is getattr(item.obj, "__code__", None):
                # CALL 的源码范围区分同一行的接收者、参数构造和最外层调用。
                # CPython 3.11 的 tb_lasti 可能指向 CALL 后的内联缓存。
                instruction = next((op for op in reversed(list(dis.get_instructions(test_frame.tb_frame.f_code)))
                                    if op.offset <= test_frame.tb_lasti), None)
                if instruction and instruction.opname in ("CALL", "CALL_KW", "CALL_FUNCTION_EX"):
                    caller = test_frame.tb_next.tb_frame.f_code
                    record.update(call_span=list(instruction.positions),
                                  callee=caller.co_name, callee_file=Path(caller.co_filename).resolve().as_posix())
            # 异常消息可能含业务数据，只传摘要供宿主核对候选事先给出的文本。
            kind = f"{error.type.__module__}.{error.type.__name__}"
            if error.type in (ValueError, TypeError, RuntimeError, IndexError, KeyError, AttributeError):
                record.update(error_class=kind, message_sha256=hashlib.sha256(str(error.value).encode("utf-8")).hexdigest())
            if kind == "builtins.TypeError":
                match = re.search(r"got an unexpected keyword argument '(\w+)'$", str(error.value))
                if match:
                    record["unexpected_keyword"] = match[1]
            elif kind in ("django.db.utils.OperationalError", "sqlite3.OperationalError"):
                match = re.fullmatch(r"no such column: (\w+\.\w+)", str(error.value))
                if match:
                    record.update(missing_column=match[1], error_class=kind)
            record.update(
                exception=error.type.__name__,
                file=Path(frame.tb_frame.f_code.co_filename).resolve().as_posix(),
                line=frame.tb_lineno,
            )
        self.phases.append(record)
        return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    node_id = sys.argv[2]
    probe = Probe(node_id)
    exit_code = pytest.main(
        ["-q", "-p", "no:cacheprovider", "--noconftest", "-c", str(root / "pytest.ini"),
         "--rootdir", str(root), str(root / node_id)],
        plugins=[probe],
    )
    print("PR_REGRESSION_PHASES " + json.dumps(probe.phases), flush=True)
    sys.exit(exit_code)
