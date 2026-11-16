import json
from pathlib import Path
import sys

import pytest


class Probe:
    def __init__(self, node_id):
        self.node_id = node_id
        self.phases = []

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        if item.nodeid != self.node_id:
            return report
        record = {"phase": report.when, "outcome": report.outcome}
        if call.excinfo is not None:
            error = call.excinfo
            frame = error.value.__traceback__
            while frame.tb_next is not None:
                frame = frame.tb_next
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
