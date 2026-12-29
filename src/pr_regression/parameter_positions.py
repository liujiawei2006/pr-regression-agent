"""为已有空过滤条件生成只改变参数位置的对照测试。"""

import ast

from pydantic import BaseModel, Field

from .agents import ModelClient, ModelError, _session
from .models import TestCase
from .source import RevisionPair


class PositionTarget(BaseModel, extra="forbid"):
    call_id: int = Field(strict=True, ge=1)
    reason: str = Field(pattern=r"\S")


class PositionTargets(BaseModel, extra="forbid"):
    targets: list[PositionTarget] = Field(max_length=3)


def enumerate_parameter_positions(
    pair: RevisionPair, test: TestCase, model: ModelClient,
) -> list[tuple[str, str, TestCase]]:
    """由模型识别可接收空过滤的位置，再由 AST 生成保留原断言的变体。"""
    tree = ast.parse(test.source)
    selector = test.node_id.partition("::")[2]
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == selector), None)
    if function is None:
        return []
    assertions = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if len(assertions) != 1 or assertions[0].lineno != test.assertion_line:
        return []
    calls = sorted(
        (n for stmt in function.body if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value
         for n in ast.walk(stmt.value) if isinstance(n, ast.Call)),
        key=lambda n: (n.lineno, n.col_offset, n.end_lineno, n.end_col_offset),
    )
    # 仅移动目标函数中唯一的显式空过滤，避免原过滤的归属不明确。
    filters = [(n, k) for n in ast.walk(function) if isinstance(n, ast.Call) for k in n.keywords
               if k.arg == "filter"]
    if len(filters) != 1:
        return []
    source, keyword = filters[0]
    if source not in calls or ast.unparse(keyword.value) != "Q()":
        return []
    eligible = {i: call for i, call in enumerate(calls, 1)
                if call is not source and isinstance(call.func, (ast.Name, ast.Attribute))
                and all(k.arg not in (None, "filter") for k in call.keywords)}
    if not eligible:
        return []

    data = {"diff": pair.diff, "test": test.source, "source_call": ast.unparse(source.func),
            "source_line": source.func.lineno,
            "calls": {i: {"line": c.func.lineno, "call": ast.unparse(c)} for i, c in eligible.items()}}
    instruction = (
        "在 calls 中列出最多三个可接收原有 filter=Q() 的公开调用。只有公开接口明确支持这个关键字作为过滤条件、"
        "参数能在目标位置求值、且仍能检验原断言的公开行为时才选。**kwargs 用于其他用途不算支持。"
        "只返回 call_id 和语义依据 reason，不写代码或改断言。证据不足时返回空 targets。"
    )
    result = _session(pair, model, instruction, data, PositionTargets, allow_read=False, retry_format=False)
    ids = [target.call_id for target in result.targets]
    if len(ids) != len(set(ids)) or not set(ids) <= eligible.keys():
        raise ModelError("参数位置审核返回未知或重复的调用编号")

    variants = []
    source.keywords.remove(keyword)
    for target in result.targets:
        dest = eligible[target.call_id]
        dest.keywords.append(keyword)
        code = ast.unparse(tree) + "\n"
        reparsed = ast.parse(code)
        # 重新排版后重新定位唯一的断言，其他语法结构必须一致。
        same_tree = ast.dump(tree) == ast.dump(reparsed)
        dest.keywords.pop()
        if not same_tree:
            continue
        assertion = next(n for n in ast.walk(reparsed) if isinstance(n, ast.Assert))
        move = (f"第 {source.func.lineno} 行 {ast.unparse(source.func)} → "
                f"第 {dest.func.lineno} 行 {ast.unparse(dest.func)} 的 filter=Q()")
        variants.append((move, target.reason, test.model_copy(update={"source": code, "assertion_line": assertion.lineno})))
    return variants
