import ast
import re

from .models import CallFailure, RunResult, Status


def matches_target_call(function: ast.FunctionDef, target: ast.Assert, failure: CallFailure) -> bool:
    """核对失败的项目调用是否直接赋值给末尾目标比较使用的变量。"""
    site = failure.project_call
    if not site or not re.fullmatch(r"[0-9a-f]{64}", failure.message_sha256 or ""):
        return False
    # 限定函数末尾的直线赋值和比较，排除条件分支及中间重赋值。
    match function.body:
        case [*_, ast.Assign(targets=[ast.Name(id=result)], value=ast.Call() as call) as assignment,
              ast.Assert(test=ast.Compare(left=ast.Name(id=actual), ops=[_]), msg=_) as last]:
            if last is not target or result != actual or assignment.end_lineno >= target.lineno:
                return False
        case _:
            return False
    if len(function.body) > 2 and function.body[-3].end_lineno >= assignment.lineno:
        return False
    if (call.lineno, call.end_lineno, call.col_offset, call.end_col_offset) != site.span:
        return False
    if not call.lineno <= failure.test_line <= call.end_lineno:
        return False
    # 同名嵌套调用可能有相同的入口和抛错点，无法唯一归因时跳过。
    matches = [node for node in ast.walk(call) if isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id == site.callee
        or isinstance(node.func, ast.Attribute) and node.func.attr == site.callee
    )]
    return matches == [call]


def judge(before: RunResult, after: RunResult) -> Status:
    """仅在旧版通过且新版目标断言或目标调用失败时确认复现。"""
    if before.outcome == "pass":
        if after.outcome in ("target_assertion_failed", "target_call_failed"):
            return "已复现"
        if after.outcome == "pass":
            return "本次未发现"
    return "待验证"
