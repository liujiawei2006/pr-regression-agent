import argparse
import ast
from collections.abc import Sequence
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from .agents import Candidate, ModelClient, ModelError, review
from .judge import judge
from .report import Evidence, Report, write_report
from .runner import run_pair
from .source import RevisionPair, SourceError, checkout_pr, read_pr


def _verify(candidate: Candidate, pair: RevisionPair, report: Report) -> Evidence:
    """对单个候选执行同一测试，保存两版原始结果和程序判定。"""
    entry = Evidence(**candidate.model_dump())
    test = candidate.test
    if report.mode == "diff" or test is None:
        entry.reason = "仅审查 diff" if report.mode == "diff" else "缺少可执行用例"
        return entry
    try:
        if test.node_id.partition("::")[0] != "test_case.py":
            raise ValueError("生成的用例必须位于 test_case.py")
        # 模型给出的目标行必须指向真实 assert，避免把普通异常位置当作行为证据。
        if not any(isinstance(node, ast.Assert) and node.lineno == test.assertion_line
                   for node in ast.walk(ast.parse(test.source))):
            raise ValueError("目标行没有 assert 语句")
        entry.before, entry.after = run_pair(
            pair.before_dir, pair.after_dir, test, image=report.image, timeout_s=30
        )
        entry.status = judge(entry.before, entry.after)
    except (SyntaxError, ValueError, OSError) as error:
        entry.reason = f"用例无法执行：{error}"
    return entry


def review_snapshot(pair: RevisionPair, report: Report, model: ModelClient) -> None:
    """在已固定的快照上执行一种模式，将证据和本轮模型用量填入报告。"""
    report.before_sha, report.after_sha = pair.before_sha, pair.after_sha
    try:
        for candidate in review(pair, report.mode, model):
            report.candidates.append(_verify(candidate, pair, report))
    finally:
        # 模型在后续请求失败时，先前成功请求的用量仍属于本轮。
        report.input_tokens, report.output_tokens = model.input_tokens, model.output_tokens


def main(argv: Sequence[str] | None = None) -> int:
    """审查一个 GitHub PR 并写出报告，报告写入成功时返回零。"""
    parser = argparse.ArgumentParser(description="验证 Python PR 的功能回归")
    parser.add_argument("url", metavar="PR_URL")
    parser.add_argument("--mode", choices=("diff", "single", "dual"), default="single")
    parser.add_argument("--image", default="pr-regression-test")
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args(argv)
    report = Report(url=args.url, mode=args.mode, image=args.image)
    started = monotonic()
    try:
        report.pr = read_pr(args.url)
        with TemporaryDirectory(prefix="pr-review-") as directory:
            pair = checkout_pr(report.pr, Path(directory))
            # 只有拿到完整快照之后才记录实际验证用的提交。
            report.before_sha, report.after_sha = pair.before_sha, pair.after_sha
            review_snapshot(pair, report, ModelClient.from_env())
    except (SourceError, ModelError, OSError) as error:
        report.reason = str(error)
    report.duration_ms = int((monotonic() - started) * 1000)
    report.status = report.summarize()
    try:
        write_report(report, args.output)
    except OSError as error:
        print(f"报告写入失败：{error}", file=sys.stderr)
        return 1
    print(f"{report.status}（{len(report.candidates)} 个候选）  {args.output}")
    for entry in report.candidates:
        print(f"  {entry.status}  {entry.path}:{entry.line}  {entry.suspected}")
    if report.reason:
        print(report.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
