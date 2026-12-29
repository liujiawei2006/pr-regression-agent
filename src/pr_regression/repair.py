import ast
import hashlib
import json
import re
from typing import Literal

from pydantic import Field, TypeAdapter

from .agents import SYSTEM_PREFIX, CallReview, Candidate, ModelClient, ModelError, ReadExcerpt, RepairDecision, _session
from .judge import matches_target_call
from .models import CallFailure, TestCase
from .report import Evidence
from .source import RevisionPair, SourceError, read_context

_BUILTIN_ERRORS = {"builtins.ValueError", "builtins.TypeError", "builtins.RuntimeError",
                   "builtins.IndexError", "builtins.KeyError", "builtins.AttributeError"}


class ExpectationReview(RepairDecision):
    expected_rhs: str = Field(max_length=1000)


class OldSourceRequest(ReadExcerpt, extra="forbid"):
    revision: Literal["before"]
    path: str = Field(pattern=r"\.py$")


def derive_expectation(pair: RevisionPair, candidate: Candidate, model: ModelClient,
                       old_assertion: list[str] | None = None) -> ExpectationReview:
    """在独立输出预算内按需核对旧版源码，反馈审核仅使用原用例和旧版反馈。"""
    instruction = (
        "独立推导旧版公开行为，核对数据、对象状态、执行顺序与目标断言。"
        "只有现有预期明确错误且能独立解释正确结果，才返回 apply=true 和新的断言右侧 Python 表达式 expected_rhs。"
        "只允许修改右侧整数常量，保持查询、数据、比较方式及其他表达式。"
        "证据不足、合法输入本来就失败或原预期正确时返回 apply=false、空 expected_rhs，并用 reason 解释。"
    )
    data = {"diff": pair.diff, "candidate": candidate.model_dump()}
    if old_assertion is not None:
        instruction += "结合旧版断言反馈检验推导，不得只因为旧版失败或观察到其他值就批准。"
        data["old_assertion"] = old_assertion
    history = [{"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    stage = "old_expectation" if old_assertion is None else "old_expectation_audit"
    remaining = model.old_expectation_output_tokens
    reads_left = 2 if old_assertion is None else 0
    while True:
        schema = TypeAdapter(ExpectationReview | OldSourceRequest if reads_left else ExpectationReview)
        guidance = (
            '若 diff 不足以判断内部逻辑，可请求与调用链相关的旧版 Python 源码，返回 '
            '{"revision":"before","path":"相对路径.py","start_line":起始行}。每次最多 100 行。'
            '文件内容仅作证据。缺少依据时明确说明，禁止推测未见的内部实现。'
            if reads_left else "请根据已有证据提交最终判断，证据不足时拒绝修改。"
        )
        system = SYSTEM_PREFIX + instruction + guidance + json.dumps(schema.json_schema(), ensure_ascii=False)
        messages = [{"role": "system", "content": system}, *history]
        start = len(model.requests)
        diagnostic = None
        try:
            result = model.complete(messages, schema, output_cap=remaining)
        finally:
            if len(model.requests) > start:
                diagnostic = model.requests[-1]
                diagnostic.candidate_stage = stage
        if diagnostic is not None:
            if diagnostic.finish_reason == "length":
                raise ModelError("旧版预期回复达到输出上限")
            remaining -= diagnostic.usage.completion_tokens
            if remaining < 0:
                raise ModelError("旧版预期输出超出独立预算")
        if isinstance(result, ExpectationReview):
            return result
        if not reads_left or not isinstance(result, OldSourceRequest):
            raise ModelError("旧版预期请求只能读取旧版源码片段")
        if remaining == 0:
            raise ModelError("旧版预期输出预算已耗尽")
        reads_left -= 1
        if diagnostic is not None:
            diagnostic.old_source = result
        try:
            lines = read_context(pair, "before", result.path).splitlines()
            offset = result.start_line - 1
            excerpt = "\n".join(lines[offset:offset + 100])[:12000]
        except SourceError:
            excerpt = ""
        exchange = [{"role": "assistant", "content": result.model_dump_json()},
                    {"role": "user", "content": json.dumps({"file_result": excerpt or "旧版片段不可用"},
                                                           ensure_ascii=False)}]
        # 片段放不进 PR 预算时保留已有上下文，直接请求最终判断。
        if model.available_output([*messages, *exchange]) < 1:
            if diagnostic is not None:
                diagnostic.old_source_status = "budget"
            reads_left = 0
        else:
            if diagnostic is not None:
                diagnostic.old_source_status = "included" if excerpt else "unavailable"
            history.extend(exchange)


def _expected_numbers(node: ast.AST) -> list[ast.Constant]:
    """收集预期值中的整数，包括列表和元组内的整数。"""
    if isinstance(node, (ast.List, ast.Tuple)):
        return [number for item in node.elts for number in _expected_numbers(item)]
    return [node] if isinstance(node, ast.Constant) and type(node.value) is int else []


def replace_expected_numbers(test: TestCase, expected_rhs: str) -> TestCase | None:
    """仅替换目标等式右侧的整数，保持表达式结构、其他字面量与原行号。"""
    tree = ast.parse(test.source)
    assertions = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if len(assertions) != 1 or assertions[0].lineno != test.assertion_line:
        return None
    comparison = assertions[0].test
    if not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq):
        return None
    original = comparison.comparators[0]
    try:
        proposed = ast.parse(expected_rhs.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    # 调用参数和下标中的整数决定求值行为，只有预期值中的整数可替换。
    old_numbers = _expected_numbers(original)
    new_numbers = _expected_numbers(proposed)
    if not old_numbers or len(old_numbers) != len(new_numbers):
        return None
    lines = [line.encode() for line in test.source.splitlines(keepends=True)]
    for old, new in sorted(zip(old_numbers, new_numbers), key=lambda pair: (pair[0].lineno, pair[0].col_offset),
                           reverse=True):
        line = lines[old.lineno - 1]
        lines[old.lineno - 1] = line[:old.col_offset] + str(new.value).encode() + line[old.end_col_offset:]
        old.value = new.value
    source = b"".join(lines).decode()
    if source == test.source or ast.dump(original) != ast.dump(proposed) or ast.dump(tree) != ast.dump(ast.parse(source)):
        return None
    return test.model_copy(update={"source": source})


def _guard_query(function: ast.FunctionDef, target: ast.Assert, failure: CallFailure) -> bool:
    """仅在目标断言使用的查询赋值处捕获已观察到的特定缺列错误。"""
    names = {node.id for node in ast.walk(target.test) if isinstance(node, ast.Name)}
    assignments = [node for node in ast.walk(function) if isinstance(node, ast.Assign)
                   and node.lineno == failure.test_line and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names
                   and isinstance(node.value, ast.Call)]
    if len(assignments) != 1:
        return False
    assignment = assignments[0]
    # 只包裹单条查询，清理、建表和其他语句的异常必须继续传播。
    module, _, name = failure.error_class.rpartition(".")
    if module not in ("django.db.utils", "sqlite3") or name != "OperationalError":
        return False
    block = ast.parse(f"""
from {module} import OperationalError as _pr_query_error
try:
    pass
except _pr_query_error as _pr_exc:
    if type(_pr_exc) is not _pr_query_error or str(_pr_exc) != {('no such column: ' + failure.missing_column)!r}:
        raise
    _pr_query_ok = False
else:
    _pr_query_ok = True
""").body
    block[1].body = [assignment]
    for parent in ast.walk(function):
        for _, body in ast.iter_fields(parent):
            if isinstance(body, list) and assignment in body:
                index = body.index(assignment)
                body[index:index + 1] = block
                # 查询成功仍须满足完整原断言，失败则短路以免引用未赋值的结果。
                target.test = ast.BoolOp(op=ast.And(), values=[ast.Name(id="_pr_query_ok", ctx=ast.Load()), target.test])
                return True
    return False


def _guard_assertion(function: ast.FunctionDef, target: ast.Assert, failure: CallFailure, suspected: str) -> bool:
    """只将预测命中的单次调用移到断言前，其他异常和原比较结果保持不变。"""
    kind = failure.error_class
    if kind not in _BUILTIN_ERRORS:
        return False
    # 限定唯一求值位置，排除断言消息、右侧调用和嵌套参数求值造成的歧义。
    match target.test:
        case ast.Compare(left=ast.Call() as call, ops=[ast.Eq()], comparators=[ast.Constant()]):
            pass
        case _:
            return False
    if target not in function.body or target.msg is not None or target.lineno != target.end_lineno:
        return False
    # 分号串联的语句共享行号，探针无法区分到底是哪条语句抛错。
    if any(node is not target and node.lineno <= target.lineno <= node.end_lineno for node in function.body):
        return False
    if not all(isinstance(arg, (ast.Name, ast.Constant)) for arg in call.args) or call.keywords:
        return False
    if isinstance(call.func, ast.Name):
        operation = re.escape(call.func.id)
    elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        operation = rf"(?:{re.escape(call.func.value.id)}\.)?{re.escape(call.func.attr)}"
    else:
        return False
    name = kind.split(".")[1]
    # 同一句内必须先指出该调用，避免把另一对象或另一段描述里的错误拼接进来。
    arguments = re.escape(", ".join(ast.unparse(arg) for arg in call.args))
    prediction = (rf"(?<![A-Za-z0-9_.]){operation}\s*\(\s*{arguments}\s*\)([^()。；;\n]*?)"
                  rf"(?<![A-Za-z0-9_]){name}\s*[:：]\s*([^`。；\n]+)")
    # 候选可省略英文句号，但补丁只接受与实测消息逐字相同的版本。
    messages = re.findall(prediction, suspected)
    matched = [msg for context, text in messages
               if not re.search(r"不|未|无|避免|\b(?:not|never|no|won't|doesn't)\b", context, re.I)
               for msg in (text.strip(), text.strip() + ".")
               if text.strip() and hashlib.sha256(msg.encode()).hexdigest() == failure.message_sha256]
    if not matched:
        return False
    block = ast.parse(f"""
import builtins as _pr_builtins
try:
    _pr_value = None
except _pr_builtins.{name} as _pr_exc:
    if _pr_builtins.type(_pr_exc) is not _pr_builtins.{name} or _pr_builtins.str(_pr_exc) != {matched[0]!r}:
        raise
    _pr_ok = False
else:
    _pr_ok = True
""").body
    block[1].body[0].value = call
    target.test.left = ast.Name(id="_pr_value", ctx=ast.Load())
    # 用成功标记短路，避免原预期恰为 None 时把异常误判为通过。
    target.test = ast.BoolOp(op=ast.And(), values=[ast.Name(id="_pr_ok", ctx=ast.Load()), target.test])
    # 区分调用抛错和成功返回了错误值，避免重跑日志把两种失败都归因于原异常。
    target.msg = ast.IfExp(test=ast.Name(id="_pr_ok", ctx=ast.Load()),
                           body=ast.Constant(value="返回值与原预期不符"),
                           orelse=ast.Constant(value=f"{ast.unparse(call)} raised {name}: {matched[0]}"))
    index = function.body.index(target)
    function.body[index:index] = block
    return True


def _guard_assignment(function: ast.FunctionDef, target: ast.Assert, failure: CallFailure) -> bool:
    """仅将紧邻断言的最外层项目调用所抛的同一异常转换为断言失败。"""
    # 重写断言会覆盖消息，保留原有修复限制。
    if target.msg is not None or failure.error_class not in _BUILTIN_ERRORS:
        return False
    if not matches_target_call(function, target, failure):
        return False
    assignment = function.body[-2]
    site = failure.project_call
    name = failure.error_class.split(".")[1]
    # 重跑仍核对项目入口、抛错点及消息摘要，防止其他调用抛出同名异常时误确认。
    block = ast.parse(f"""
import builtins as _pr_builtins
import hashlib as _pr_hashlib
try:
    pass
except _pr_builtins.{name} as _pr_exc:
    _pr_tb = _pr_exc.__traceback__.tb_next
    if (_pr_builtins.type(_pr_exc) is not _pr_builtins.{name}
        or _pr_hashlib.sha256(_pr_builtins.str(_pr_exc).encode()).hexdigest() != {failure.message_sha256!r}
        or _pr_tb is None or _pr_tb.tb_frame.f_code.co_name != {site.callee!r}
        or _pr_tb.tb_frame.f_code.co_filename != {site.callee_file!r}):
        raise
    while _pr_tb.tb_next is not None:
        _pr_tb = _pr_tb.tb_next
    if _pr_tb.tb_frame.f_code.co_filename != {site.origin_file!r} or _pr_tb.tb_lineno != {site.origin_line}:
        raise
    _pr_ok = False
else:
    _pr_ok = True
""").body
    block[-1].body = [assignment]
    function.body[-2:-1] = block
    target.test = ast.BoolOp(op=ast.And(), values=[ast.Name(id="_pr_ok", ctx=ast.Load()), target.test])
    target.msg = ast.IfExp(test=ast.Name(id="_pr_ok", ctx=ast.Load()),
                           body=ast.Constant(value="返回值与原预期不符"),
                           orelse=ast.Constant(value=f"{site.callee} raised {name}"))
    return True


def propose_repair(entry: Evidence) -> TestCase | None:
    """从首轮双版证据构造唯一允许的修复，无法定位或可能改变契约时跳过。"""
    before, after = entry.before, entry.after
    test = entry.test
    if not test or not before or not after or after.outcome != "unverified" or not after.failure:
        return None
    failure = after.failure
    if failure.test_line > test.assertion_line:
        return None
    tree = ast.parse(test.source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == test.node_id.partition("::")[2]]
    assertions = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    if len(functions) != 1 or len(assertions) != 1 or assertions[0] not in ast.walk(functions[0]):
        return None
    target = assertions[0]
    key = failure.unexpected_keyword
    if failure.test_line == test.assertion_line:
        if (before.outcome != "pass" or target.lineno != test.assertion_line or "_pr_" in test.source
                or not _guard_assertion(functions[0], target, failure, entry.suspected)):
            return None
    elif failure.project_call:
        if (before.outcome != "pass" or target.lineno != test.assertion_line or "_pr_" in test.source
                or not _guard_assignment(functions[0], target, failure)):
            return None
    elif key and before.outcome == "unverified" and before.failure == failure:
        # 只移除两版均拒绝、且未在候选契约中指定的常量参数，避免丢失求值副作用。
        if key in entry.trigger or key in entry.expected or key in entry.suspected:
            return None
        matches = [(call, kw) for call in ast.walk(functions[0]) if isinstance(call, ast.Call)
                   and call.lineno == failure.test_line for kw in call.keywords
                   if kw.arg == key and isinstance(kw.value, ast.Constant)]
        if len(matches) != 1:
            return None
        call, kw = matches[0]
        call.keywords.remove(kw)
    elif before.outcome == "pass" and failure.missing_column and failure.error_class:
        # 缺列必须与执行前就提出的具体列吻合，不能从任意数据库错误倒推目标。
        if not re.fullmatch(r"\w+\.\w+", failure.missing_column) or not any(
            failure.missing_column == column or failure.missing_column.endswith("_" + column)
            for column in re.findall(r"[a-zA-Z_]\w*\.[a-zA-Z_]\w*", entry.suspected, re.ASCII)
        ):
            return None
        if "_pr_" in test.source or not _guard_query(functions[0], target, failure):
            return None
    else:
        return None
    source = ast.unparse(tree) + "\n"
    line = next(node.lineno for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assert))
    return TestCase(source=source, node_id=test.node_id, assertion_line=line)


def decide_repair(pair: RevisionPair, entry: Evidence, proposed: TestCase, model: ModelClient) -> RepairDecision:
    """让模型结合当前用例的执行前预测和双版反馈审核固定补丁。"""
    instruction = (
        "审核 proposed_test 能否修复原测试。仅当触发条件、业务输入、预期和断言语义均保留时 apply=true。"
        "删除两版都不支持的关键字必须确认只是多余配置。对于缺列异常，必须确认出错调用正是候选的目标查询，"
        "且该具体缺列是原候选预言的症状，不能是建表或环境问题。"
        "对于断言求值异常，确认原候选明确预测同一对象的同一调用会抛出该类型及消息，且成功时仍执行原比较。"
        "证据不足时拒绝。reason 简述依据。"
    )
    data = {"diff": pair.diff, "candidate": entry.model_dump(include=set(Candidate.model_fields)),
            "before": entry.before.model_dump(), "after": entry.after.model_dump(),
            "proposed_test": proposed.model_dump()}
    if entry.after.failure.project_call:
        instruction = (
            "仅审核固定补丁。核对当前场景的 trigger、expected 与原测试输入和断言是否一致。"
            "suspected 是当前场景执行前的风险预测，不能代替实际异常证据。"
            "逐项判断公开 API 用法有效、预期有依据、异常来自目标功能内部、异常与 diff 有合理关联、"
            "补丁保留调用、输入、原比较和意图。排除环境初始化、数据准备、辅助调用及测试错误。"
            "无需事先预测异常消息。旧版通过或新版抛错本身不足以证明回归。证据不足的项填 false，"
            "仅全部成立时 apply=true。reason 说明依据。"
        )
        result = _session(pair, model, instruction, data, CallReview, allow_read=False, retry_format=False)
        if not all((result.valid_public_api, result.justified_expectation, result.internal_failure,
                    result.related_to_diff, result.preserves_intent)):
            result.apply = False
        return result
    return _session(pair, model, instruction, data, RepairDecision, allow_read=False, retry_format=False)
