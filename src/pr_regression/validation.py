import ast
from collections import Counter
from dataclasses import dataclass
import re
import textwrap

from pydantic import BaseModel


class Validation(BaseModel):
    original_source: str
    executed_source: str | None = None
    outer_syntax_valid: bool = False
    inner_syntax_valid: bool | None = None
    error_type: str | None = None
    error_detail: str | None = None
    repair_attempted: bool = False
    repair_applied: bool = False
    repair_type: str | None = None
    revalidation_passed: bool | None = None


@dataclass(frozen=True)
class _String:
    text: str
    literal: ast.Constant
    bindings: tuple[str, ...] = ()


def _string(expr: ast.expr, values: dict[str, _String], paths: dict[str, str]) -> _String | None:
    """仅展开白名单中的字符串表达式，并保留可精确修改的原始字面量位置。"""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return _String(expr.value, expr)
    if isinstance(expr, ast.Name):
        return values.get(expr.id)
    if not isinstance(expr, ast.Call) or expr.keywords:
        return None
    func = expr.func
    if len(expr.args) == 1 and ast.unparse(func) in ("textwrap.dedent", "dedent"):
        arg = _string(expr.args[0], values, paths)
        return _String(textwrap.dedent(arg.text), arg.literal, arg.bindings) if arg else None
    if not isinstance(func, ast.Attribute) or func.attr != "replace" or len(expr.args) != 2:
        return None
    base = _string(func.value, values, paths)
    old = _string(expr.args[0], values, paths)
    new = _string(expr.args[1], values, paths)
    if not base or not old or not old.text:
        return None
    if new:
        replacement = new.text
    elif (match := re.fullmatch(r"repr\(str\((\w+)\)\)", ast.unparse(expr.args[1]))) and match[1] in paths:
        # 临时路径在运行时才确定，但 repr(str(path)) 在独立占位符处必为一个字符串字面量。
        if not old.text.isidentifier() or base.text.count(old.text) != 1 or f"({old.text})" not in base.text:
            return None
        replacement = repr("temporary_path")
    else:
        return None
    # 限制连续替换导致的本地字符串膨胀。
    size = len(base.text) + base.text.count(old.text) * (len(replacement) - len(old.text))
    if size > 1_048_576:
        return None
    return _String(base.text.replace(old.text, replacement), base.literal, base.bindings)


def _path(expr: ast.expr, values: dict[str, _String], paths: dict[str, str]) -> str | None:
    """识别路径表达式的文件名，避免把动态路径当作已知脚本正文。"""
    if isinstance(expr, ast.Name):
        return paths.get(expr.id)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        part = expr.right
    elif isinstance(expr, ast.Call) and ast.unparse(expr.func) in ("Path", "pathlib.Path") and expr.args:
        part = expr.args[-1]
    else:
        return None
    filename = _string(part, values, paths)
    return filename.text if filename else None


def _scripts(module: ast.Module, selector: str) -> list[_String]:
    """按目标测试的直线执行顺序收集写到 .py 路径的可确定脚本。"""
    funcs = [f for f in module.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
             and f.name == selector]
    if len(funcs) != 1:
        return []
    values: dict[str, _String] = {}
    paths: dict[str, str] = {}
    scripts = []
    for stmt in funcs[0].body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            value = _string(stmt.value, values, paths)
            path = _path(stmt.value, values, paths)
            values.pop(name, None)
            paths.pop(name, None)
            if value:
                values[name] = _String(value.text, value.literal, (*value.bindings, name))
            if path:
                paths[name] = path
            continue
        # 分支、循环或动态重赋值后，不能继续使用此前的绑定。
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                values.pop(node.id, None)
                paths.pop(node.id, None)
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "write_text":
            continue
        filename = _path(call.func.value, values, paths)
        if not filename or not filename.endswith(".py"):
            continue
        data = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "data"), None)
        if data is not None and (script := _string(data, values, paths)):
            scripts.append(script)
    return scripts


# 仅匹配普通多行字符串内独占一行的 write(name + "\n")，不替换外层断言或日志。
_NEWLINE = re.compile(r"""(?m)^[ \t]*\w+\.write\(\w+[ \t]*\+[ \t]*(['"])(\\n)\1\)[ \t]*\r?$""")


def _repair_newline(source: str, module: ast.Module, script: _String) -> str | None:
    """仅在失效脚本能唯一定位到未转义的写日志语句时插入一个反斜杠。"""
    # 共享字面量可能也被当作业务输入或断言依据，只允许单一路径流入脚本写入点。
    uses = Counter(n.id for n in ast.walk(module) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
    if any(uses[name] != count for name, count in Counter(script.bindings).items()):
        return None
    literal = script.literal
    segment = ast.get_source_segment(source, literal)
    if not segment or not segment.startswith(('"""', "'''")):
        return None
    matches = list(_NEWLINE.finditer(segment))
    if len(matches) != 1 or matches[0][0].strip().replace("\\n", "\n") not in script.text:
        return None
    # AST 列偏移按 UTF-8 字节计，匹配位置按字符计。保留所有行号及原始换行格式。
    raw = source.encode()
    start = sum(map(len, raw.splitlines(keepends=True)[:literal.lineno - 1])) + literal.col_offset
    offset = start + len(segment[:matches[0].start(2)].encode())
    return (raw[:offset] + b"\\" + raw[offset:]).decode()


def validate_source(source: str, selector: str, record: Validation) -> tuple[str, ast.Module]:
    """检查外层及可静态展开的内层语法，仅在全部复检通过后返回修复源码。"""
    try:
        module = ast.parse(source)
    except SyntaxError as error:
        record.error_type = type(error).__name__
        record.error_detail = str(error)
        raise
    record.outer_syntax_valid = True
    scripts = _scripts(module, selector)
    for script in scripts:
        try:
            ast.parse(script.text, filename="<embedded>")
        except SyntaxError as error:
            record.inner_syntax_valid = False
            record.error_type = type(error).__name__
            record.error_detail = str(error)
            repaired = _repair_newline(source, module, script)
            if repaired is None:
                raise
            record.repair_attempted = True
            record.repair_type = "newline_escape"
            record.revalidation_passed = False
            module = ast.parse(repaired)
            checked = _scripts(module, selector)
            # 不能因静态提取失败或另一个脚本仍有错误而放行。
            if len(checked) != len(scripts):
                raise
            for item in checked:
                ast.parse(item.text, filename="<embedded>")
            record.revalidation_passed = True
            record.repair_applied = True
            return repaired, module
    record.inner_syntax_valid = True if scripts else None
    return source, module
