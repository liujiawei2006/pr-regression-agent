import argparse
import ast
from collections.abc import Sequence
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from .agents import (
    Candidate, ModelClient, ModelError, Refinement, RepairDecision, Variant, Variants, enumerate_scenarios,
    TriggerCheck, check_trigger, explore_empty_findings, generate_scenario_tests, generate_variants, review,
)
from .callers import RetrievalUse, retrieve_callers
from .dimensions import ScenarioPlan
from .judge import judge
from .parameter_positions import enumerate_parameter_positions
from .preflight import preflight
from .repair import decide_repair, derive_expectation, propose_repair, replace_expected_numbers
from .report import Evidence, ParameterPositionTrial, Report, write_report
from .runner import run_pair
from .source import RevisionPair, SourceError, checkout_pr, read_pr
from .validation import Validation, validate_source


CALLER_RETRIEVAL_ENABLED = False


def resolve_caller_retrieval(requested: bool) -> bool:
    """统一处理旧命令和实验脚本的检索请求，确保报告记录实际开关状态。"""
    if requested and not CALLER_RETRIEVAL_ENABLED:
        print("源码检索已关闭，已忽略本次检索请求。", file=sys.stderr)
        return False
    return requested


def _verify(candidate: Candidate, pair: RevisionPair, report: Report, *, logs: dict[str, str] | None = None) -> Evidence:
    """预检用例，用同一份源码执行两版并按需收集本地日志。"""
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
            pair.before_dir, pair.after_dir, entry.test, image=report.image, timeout_s=30,
            **({"logs": logs} if logs is not None else {})
        )
        entry.validation.executed_source = source
        entry.status = judge(entry.before, entry.after)
    except (SyntaxError, ValueError, OSError) as error:
        entry.reason = f"用例无法执行：{error}"
    return entry


def _verify_case(candidate: Candidate, pair: RevisionPair, report: Report, model: ModelClient, *,
                 capture_logs: bool = False) -> Evidence:
    """审核最终执行源码是否覆盖候选前提，保留原始两版结果供复核。"""
    entry = _execute_case(candidate, pair, report, model, capture_logs=capture_logs or report.check_trigger)
    if report.check_trigger and entry.before and entry.after and entry.test:
        # 只传候选触发描述、实际测试与预检环境，避免结果影响审核。
        try:
            entry.trigger_check = check_trigger(entry, report.execution_context, model)
        except ModelError as error:
            entry.trigger_check = TriggerCheck(verdict="unknown", reason=str(error))
        if entry.trigger_check.verdict != "matched":
            entry.status = "待验证"
            entry.reason = "触发条件未确认：" + entry.trigger_check.reason
    return entry


def _execute_case(candidate: Candidate, pair: RevisionPair, report: Report, model: ModelClient, *,
                  capture_logs: bool) -> Evidence:
    """对初始用例和变体执行可选的独立预期推导及一次反馈修复。"""
    prediction = prediction_error = None
    if report.mode == "dual" and report.check_old_expectation and candidate.test:
        try:
            prediction = derive_expectation(pair, candidate, model).model_dump()
        except ModelError as error:
            prediction_error = str(error)
    repair = report.mode == "dual" and report.repair_tests
    logs = {} if repair or capture_logs else None
    entry = _verify(candidate, pair, report, logs=logs)
    if capture_logs:
        entry.execution_logs = logs
    entry.expectation_prediction = prediction or ({"error": prediction_error} if prediction_error else None)
    if not repair or entry.status != "待验证":
        return entry
    if (report.check_old_expectation and entry.before and entry.after
            and entry.before.outcome == entry.after.outcome == "target_assertion_failed"):
        # 原两版都在目标断言失败才走数值审核，审核材料只取旧版。
        entry.execution_logs = logs
        old_lines = [line[:500] for line in logs.get("before", "").splitlines() if line.startswith("E ")][:12]
        if not old_lines:
            return entry
        try:
            audit = derive_expectation(pair, candidate.model_copy(update={"test": entry.test}), model, old_lines)
        except ModelError as error:
            entry.retry_error = str(error)
            return entry
        entry.expectation_audit = audit.model_dump()
        proposed = replace_expected_numbers(entry.test, audit.expected_rhs) if audit.apply else None
        if proposed is None:
            return entry
        entry.proposed_test = proposed
        retry_logs = {}
        revised = candidate.model_copy(update={"test": proposed, "expected": audit.expected_rhs})
        repaired = _verify(revised, pair, report, logs=retry_logs)
        repaired.execution_logs = retry_logs
        repaired.initial_attempt = entry
        repaired.expectation_prediction = prediction
        repaired.expectation_audit = audit.model_dump()
        repaired.repair_decision = RepairDecision(apply=True, reason=audit.reason)
        return repaired
    proposed = propose_repair(entry)
    if proposed is None:
        return entry
    entry.execution_logs = logs
    entry.proposed_test = proposed
    try:
        decision = decide_repair(pair, entry, proposed, model)
    except ModelError as error:
        entry.retry_error = str(error)
        return entry
    if not decision.apply:
        entry.repair_decision = decision
        return entry
    retry_logs = {}
    repaired = _verify(candidate.model_copy(update={"test": proposed}), pair, report, logs=retry_logs)
    repaired.execution_logs = retry_logs
    repaired.initial_attempt = entry
    repaired.repair_decision = decision
    return repaired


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


def _select_variants(variants: Variants, count: int, seen_tests: set[str]) -> tuple[list[Variant], list[str]]:
    """按场景编号和测试语法树去重，保留可执行的变体及跳过原因。"""
    seen_ids = set()
    selected = []
    errors = []
    for variant in variants.variants:
        index = variant.scenario_id
        if index > count or index in seen_ids:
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
        selected.append(variant)
    return selected, errors


def _scenario_sources(pair: RevisionPair, report: Report, entry: Evidence | None = None) -> RetrievalUse | None:
    """仅在首次枚举时读取快照，同一 PR 的各探索分支复用片段并分别记账。"""
    if not report.retrieve_callers:
        return None
    if report.caller_retrieval is None:
        report.caller_retrieval = retrieve_callers(pair)
    if entry is None:
        use = RetrievalUse(branch="empty_candidates")
    else:
        index = next(i for i, candidate in enumerate(report.candidates, 1) if candidate is entry)
        use = RetrievalUse(branch="related" if entry.status == "已复现" else "both_pass", candidate_index=index)
    use.snippets = report.caller_retrieval.snippets
    report.caller_retrieval.uses.append(use)
    return use


def _verify_variants(entry: Evidence, pair: RevisionPair, report: Report, model: ModelClient) -> Evidence:
    """按当前场景策略验证变体，并保留初次验证及场景选择证据。"""
    related = entry.status == "已复现"
    retrieval = _scenario_sources(pair, report, entry)
    # 在首次请求前挂载计划，后续预算不足时仍能查看已完成的步骤。
    entry.scenario_plan = plan = (
        ScenarioPlan(risk_ranked=report.risk_ranked_scenarios) if report.structured_scenarios else None
    )
    exploration = enumerate_scenarios(pair, entry, entry.before, entry.after, model, retrieval=retrieval, plan=plan,
                                      context_bytes=report.execution_context.input_bytes())
    entry.exploration = exploration
    if not related:
        entry.refinement = Refinement(same_value=exploration.same_value, changed_condition="尚未找到反例", test=None)
    if not exploration.scenarios:
        return entry

    variants = generate_variants(pair, entry, exploration.scenarios, model, context=report.execution_context,
                                 plan=plan, related=related)
    count = len(plan.selected_ids) if plan else len(exploration.scenarios)
    selected, errors = _select_variants(variants, count, {_test_signature(entry.test.source)})
    if plan:
        plan.accepted_ids = [v.scenario_id for v in selected]
    attempts = []
    for variant in selected:
        index = variant.scenario_id
        condition = exploration.scenarios[index - 1]
        candidate = Candidate(path=entry.path, line=entry.line, trigger=condition, expected=variant.expected,
                              suspected=variant.suspected, test=variant.test)
        attempt = _verify_case(candidate, pair, report, model)
        if retrieval:
            retrieval.record_attempt(index, executed=attempt.before is not None and attempt.after is not None,
                                     confirmed=attempt.status == "已复现")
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
    initial = entry.model_copy(update={"refinement": None, "exploration": None, "scenario_plan": None, "retry_error": ""})
    # 变体自己的修复前证据保留在 attempts 中，顶层 initial_attempt 仍指向初始候选。
    errors = "；".join(filter(None, (best.retry_error, entry.retry_error)))
    return best.model_copy(update={"initial_attempt": initial, "variant_attempts": attempts,
                                   "exploration": exploration, "scenario_plan": plan, "retry_error": errors})


def _verify_parameter_positions(pair: RevisionPair, report: Report, model: ModelClient) -> None:
    """常规审查完成后，用剩余预算验证去重后的原用例参数位置。"""
    if not report.enumerate_parameter_positions:
        return
    pending = list(reversed(report.candidates))
    seen = set()
    while pending:
        entry = pending.pop()
        pending.extend(reversed(entry.variant_attempts))
        if entry.initial_attempt:
            # 修复或变体提升后的报告节点仍以实际执行的原件为搬移来源。
            pending.append(entry.initial_attempt)
            continue
        if not (entry.test and entry.before and entry.after):
            continue
        signature = _test_signature(entry.test.source)
        if signature in seen:
            continue
        seen.add(signature)
        trial = ParameterPositionTrial(original_test=entry.test)
        try:
            positions = enumerate_parameter_positions(pair, entry.test, model)
        except ModelError as error:
            trial.error = str(error)
            report.parameter_position_trials.append(trial)
            continue
        if not positions:
            continue
        report.parameter_position_trials.append(trial)
        for move, reason, test in positions:
            candidate = Candidate(path=entry.path, line=entry.line, trigger=move,
                                  expected=entry.expected, suspected=reason, test=test)
            trial.variants.append(_verify_case(candidate, pair, report, model, capture_logs=True))


def review_snapshot(pair: RevisionPair, report: Report, model: ModelClient) -> None:
    """核验双版环境并按报告配置执行固定快照的审查、探索与修复。"""
    report.before_sha, report.after_sha = pair.before_sha, pair.after_sha
    # 旧实验脚本会直接构造 Report 并绕过 CLI 参数解析。
    report.retrieve_callers = resolve_caller_retrieval(report.retrieve_callers)
    report.risk_ranked_scenarios = report.mode == "dual" and report.risk_ranked_scenarios
    report.structured_scenarios = report.mode == "dual" and (report.structured_scenarios or report.risk_ranked_scenarios)
    report.check_old_expectation = report.mode == "dual" and report.check_old_expectation
    report.check_trigger = report.mode == "dual" and report.check_trigger
    report.enumerate_parameter_positions = report.mode == "dual" and report.enumerate_parameter_positions
    report.caller_retrieval = None
    if report.mode != "diff":
        # 在首次模型请求前拦截环境故障，避免将无法执行的审查计作未发现。
        report.execution_context = preflight(pair.before_dir, pair.after_dir, image=report.image)
        if report.execution_context.errors:
            report.reason = "Docker 预检失败：" + "；".join(report.execution_context.errors)
            return
    related_source = None
    try:
        candidates = review(pair, report.mode, model, context=report.execution_context)
        if report.mode == "dual" and not candidates:
            retrieval = _scenario_sources(pair, report)
            report.scenario_plan = plan = (
                ScenarioPlan(risk_ranked=report.risk_ranked_scenarios) if report.structured_scenarios else None
            )
            report.public_scenarios = explore_empty_findings(pair, model, context=report.execution_context,
                                                             retrieval=retrieval, plan=plan)
            scenarios = report.public_scenarios.scenarios
            if not scenarios:
                return
            variants = generate_scenario_tests(pair, report.public_scenarios, model,
                                               context=report.execution_context, plan=plan)
            count = len(plan.selected_ids) if plan else len(scenarios)
            selected, errors = _select_variants(variants, count, set())
            if plan:
                plan.accepted_ids = [v.scenario_id for v in selected]
            report.reason = "；".join(errors)
            for variant in selected:
                scenario = scenarios[variant.scenario_id - 1]
                candidate = Candidate(path=scenario.path, line=scenario.line, trigger=scenario.trigger,
                                      expected=variant.expected, suspected=variant.suspected, test=variant.test)
                entry = _verify_case(candidate, pair, report, model)
                entry.public_scenario_id = variant.scenario_id
                if retrieval:
                    retrieval.record_attempt(variant.scenario_id,
                                             executed=entry.before is not None and entry.after is not None,
                                             confirmed=entry.status == "已复现")
                report.candidates.append(entry)
            _verify_parameter_positions(pair, report, model)
            # 补充场景与既有变体一样只验证一轮，避免递归探索。
            return
        for candidate in candidates:
            entry = _verify_case(candidate, pair, report, model)
            report.candidates.append(entry)
            if entry.trigger_check and entry.trigger_check.verdict != "matched":
                continue
            if entry.repair_decision is not None or entry.retry_error:
                # 修复后的结果不能作为新场景的起点。
                continue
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
        _verify_parameter_positions(pair, report, model)
    finally:
        # 模型在后续请求失败时，先前成功请求的用量仍属于本轮。
        report.input_tokens, report.output_tokens = model.input_tokens, model.output_tokens
        report.requests = list(model.requests)


def main(argv: Sequence[str] | None = None) -> int:
    """审查一个 GitHub PR 并写出报告，报告写入成功时返回零。"""
    parser = argparse.ArgumentParser(description="验证 Python PR 的功能回归")
    parser.add_argument("url", metavar="PR_URL")
    parser.add_argument("--mode", choices=("diff", "single", "dual"), default="dual")
    parser.add_argument("--check-trigger", action="store_true", help="仅 dual：审核实际用例是否满足候选触发条件")
    parser.add_argument("--structured-scenarios", action="store_true", help="仅 dual：启用结构化场景组合")
    parser.add_argument("--risk-ranked-scenarios", action="store_true", help="仅 dual：启用结构化组合与五维风险排序")
    parser.add_argument("--check-old-expectation", action="store_true", help="仅 dual：独立推导旧版预期，配合 --repair-tests 审核数值预期")
    parser.add_argument("--enumerate-parameter-positions", action="store_true", help="仅 dual：验证空过滤参数的其他调用位置")
    parser.add_argument("--explore-related", action="store_true",
                        help="仅 dual：对首个直接复现的候选追加一轮关联场景验证")
    parser.add_argument("--retrieve-callers", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repair-tests", action="store_true",
                        help="仅 dual：对符合条件的待验证用例尝试一次执行反馈修复")
    parser.add_argument("--image", default="pr-regression-test")
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args(argv)
    if args.check_trigger and args.mode != "dual":
        parser.error("--check-trigger 仅支持 dual 模式")
    if args.risk_ranked_scenarios and args.mode != "dual":
        parser.error("--risk-ranked-scenarios 仅支持 dual 模式")
    if args.structured_scenarios and args.mode != "dual":
        parser.error("--structured-scenarios 仅支持 dual 模式")
    if args.check_old_expectation and args.mode != "dual":
        parser.error("--check-old-expectation 仅支持 dual 模式")
    if args.enumerate_parameter_positions and args.mode != "dual":
        parser.error("--enumerate-parameter-positions 仅支持 dual 模式")
    if args.explore_related and args.mode != "dual":
        parser.error("--explore-related 仅支持 dual 模式")
    if args.retrieve_callers and args.mode != "dual":
        parser.error("--retrieve-callers 仅支持 dual 模式")
    if args.repair_tests and args.mode != "dual":
        parser.error("--repair-tests 仅支持 dual 模式")
    report = Report(url=args.url, mode=args.mode, image=args.image, explore_related=args.explore_related,
                    structured_scenarios=args.structured_scenarios or args.risk_ranked_scenarios,
                    risk_ranked_scenarios=args.risk_ranked_scenarios,
                    check_old_expectation=args.check_old_expectation,
                    check_trigger=args.check_trigger,
                    enumerate_parameter_positions=args.enumerate_parameter_positions,
                    repair_tests=args.repair_tests, retrieve_callers=resolve_caller_retrieval(args.retrieve_callers))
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
    for trial in report.parameter_position_trials:
        for variant in trial.variants:
            print(f"  {variant.status}  {variant.trigger}")
    if report.reason:
        print(report.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
