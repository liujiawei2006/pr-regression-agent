import argparse
import ast
from collections.abc import Sequence
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from .agents import Candidate, ModelClient, ModelError, Refinement, enumerate_scenarios, generate_variants, review
from .judge import judge
from .report import Evidence, Report, write_report
from .runner import run_pair
from .source import RevisionPair, SourceError, checkout_pr, read_pr
from .validation import Validation, validate_source


def _verify(candidate: Candidate, pair: RevisionPair, report: Report) -> Evidence:
    """预检生成用例，并用同一份通过预检的源码执行两版和记录证据。"""
    entry = Evidence(**candidate.model_dump())
    test = candidate.test
    if report.mode == "diff" or test is None:
        entry.reason = "仅审查 diff" if report.mode == "diff" else "缺少可执行用例"
        return entry
    try:
        if test.node_id.partition("::")[0] != "test_case.py":
            raise ValueError("生成的用例必须位于 test_case.py")
        selector = test.node_id.partition("::")[2]
        entry.validation = Validation(original_source=test.source)
        source, module = validate_source(test.source, selector, entry.validation)
        # 模型给出的目标行必须指向真实 assert，避免把普通异常位置当作行为证据。
        assertions = [node for node in ast.walk(module) if isinstance(node, ast.Assert)]
        if not any(node.lineno == test.assertion_line for node in assertions):
            # 仅在整份用例有唯一断言且它直接属于目标函数时纠正模型的行号。
            if len(assertions) != 1 or not any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == selector and assertions[0] in node.body for node in module.body
            ):
                raise ValueError("目标行没有 assert 语句")
            test = test.model_copy(update={"assertion_line": assertions[0].lineno})
        # 后续场景探索也应使用双版本实际运行的用例。
        entry.test = test.model_copy(update={"source": source})
        entry.before, entry.after = run_pair(
            pair.before_dir, pair.after_dir, entry.test, image=report.image, timeout_s=30
        )
        entry.validation.executed_source = source
        entry.status = judge(entry.before, entry.after)
    except (SyntaxError, ValueError, OSError) as error:
        entry.reason = f"用例无法执行：{error}"
    return entry


def _test_signature(source: str) -> str:
    """忽略注释、排版和外层用例改名，保留实际调用与断言差异。"""
    try:
        module = ast.parse(source)
    except SyntaxError:
        # 交给正式验证入口记录具体语法错误。
        return source.strip()
    functions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name.startswith("test_")]
    if len(functions) == 1:
        functions[0].name = "test_case"
    return ast.dump(module)


def _verify_variants(entry: Evidence, pair: RevisionPair, report: Report, model: ModelClient) -> Evidence:
    """枚举场景并逐个验证变体，已复现的来源候选始终保留在顶层。"""
    related = entry.status == "已复现"
    exploration = enumerate_scenarios(pair, entry, entry.before, entry.after, model)
    entry.exploration = exploration
    if not related:
        entry.refinement = Refinement(same_value=exploration.same_value, changed_condition="尚未找到反例", test=None)
    if not exploration.scenarios:
        return entry

    variants = generate_variants(pair, entry, exploration.scenarios, model)
    seen_ids = set()
    seen_tests = {_test_signature(entry.test.source)}
    attempts = []
    errors = []
    for variant in variants.variants:
        index = variant.scenario_id
        if index > len(exploration.scenarios) or index in seen_ids:
            errors.append(f"场景编号 {index} 越界或重复")
            continue
        if variant.test is None:
            continue
        signature = _test_signature(variant.test.source)
        if signature in seen_tests:
            errors.append(f"场景 {index} 返回了相同用例")
            continue
        seen_ids.add(index)
        seen_tests.add(signature)
        condition = exploration.scenarios[index - 1]
        candidate = Candidate(path=entry.path, line=entry.line, trigger=condition, expected=entry.expected,
                              suspected=entry.suspected, test=variant.test)
        attempt = _verify(candidate, pair, report)
        attempt.refinement = Refinement(same_value=exploration.same_value, changed_condition=condition,
                                        test=attempt.test)
        attempts.append(attempt)

    entry.retry_error = "；".join(errors)
    if related:
        entry.variant_attempts = attempts
        return entry
    if not attempts:
        return entry
    # 顶层沿用单个候选的证据格式，避免多个变体被统计成多个独立候选。
    priority = {"已复现": 2, "待验证": 1, "本次未发现": 0}
    best = max(attempts, key=lambda attempt: priority[attempt.status])
    initial = entry.model_copy(update={"refinement": None, "exploration": None, "retry_error": ""})
    return best.model_copy(update={"initial_attempt": initial, "variant_attempts": attempts,
                                   "exploration": exploration, "retry_error": entry.retry_error})


def review_snapshot(pair: RevisionPair, report: Report, model: ModelClient) -> None:
    """在固定快照验证候选，按配置为首个直接复现的候选追加一次关联探索。"""
    report.before_sha, report.after_sha = pair.before_sha, pair.after_sha
    related_source = None
    try:
        for candidate in review(pair, report.mode, model):
            entry = _verify(candidate, pair, report)
            report.candidates.append(entry)
            # 仅选首轮直接复现的候选，等常规验证结束后再使用剩余额度，避免变体递归扩展。
            if (report.mode == "dual" and report.explore_related and related_source is None
                    and entry.status == "已复现"):
                related_source = entry
            if (report.mode != "dual" or entry.before is None or entry.after is None
                    or entry.before.outcome != "pass" or entry.after.outcome != "pass"):
                continue
            try:
                report.candidates[-1] = _verify_variants(entry, pair, report, model)
            except ModelError as error:
                entry.retry_error = str(error)
        if related_source is not None:
            try:
                _verify_variants(related_source, pair, report, model)
            except ModelError as error:
                related_source.retry_error = str(error)
    finally:
        # 模型在后续请求失败时，先前成功请求的用量仍属于本轮。
        report.input_tokens, report.output_tokens = model.input_tokens, model.output_tokens
        report.requests = list(model.requests)


def main(argv: Sequence[str] | None = None) -> int:
    """审查一个 GitHub PR 并写出报告，报告写入成功时返回零。"""
    parser = argparse.ArgumentParser(description="验证 Python PR 的功能回归")
    parser.add_argument("url", metavar="PR_URL")
    parser.add_argument("--mode", choices=("diff", "single", "dual"), default="dual")
    parser.add_argument("--explore-related", action="store_true",
                        help="仅 dual：对首个直接复现的候选追加一轮关联场景验证")
    parser.add_argument("--image", default="pr-regression-test")
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args(argv)
    if args.explore_related and args.mode != "dual":
        parser.error("--explore-related 仅支持 dual 模式")
    report = Report(url=args.url, mode=args.mode, image=args.image, explore_related=args.explore_related)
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
