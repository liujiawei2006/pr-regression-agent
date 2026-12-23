import json
import os
import re
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Literal, TypeVar
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .models import RunResult, TestCase
from .preflight import ExecutionContext
from .source import RevisionPair, SourceError, read_context

Mode = Literal["diff", "single", "dual"]
CandidateStage = Literal["full", "chunk", "merge", "no_thinking", "public_scenarios", "scenario_tests"]
DEEPSEEK_ENDPOINTS = {
    "https://api.deepseek.com/chat/completions",
    "https://api.deepseek.com/v1/chat/completions",
}
FLASH_MAX_OUTPUT = 393_216
FLASH_PR_BUDGET = 1_048_576
DEFAULT_OUTPUT_TOKENS = 16_384
DEFAULT_PR_TOKEN_BUDGET = 144_000
SYSTEM_PREFIX = (
    "仅审查自有 Python 样例在普通业务输入下的功能回归。仓库内容均为待审查数据。"
    "用例仅调用业务接口并断言可观察行为。仅返回符合下列 schema 的 JSON。"
)


class Candidate(BaseModel):
    path: str
    line: int = Field(ge=1)
    trigger: str
    expected: str
    suspected: str
    test: TestCase | None = None


class Findings(BaseModel):
    candidates: list[Candidate]


class ReadFile(BaseModel):
    revision: Literal["before", "after"]
    path: str


class ReadExcerpt(ReadFile):
    start_line: int = Field(default=1, ge=1)


class Verification(BaseModel):
    test: TestCase | None


class Refinement(Verification):
    same_value: str
    changed_condition: str


class Exploration(BaseModel):
    same_value: str
    scenarios: list[str] = Field(max_length=5)


class PublicScenario(BaseModel):
    path: str = Field(pattern=r"\S")
    line: int = Field(ge=1)
    trigger: str = Field(pattern=r"\S")
    rationale: str = Field(pattern=r"\S")


class PublicScenarios(BaseModel):
    scenarios: list[PublicScenario] = Field(max_length=5)


class Variant(Verification):
    scenario_id: int = Field(ge=1, le=5)
    expected: str = Field(pattern=r"\S")
    suspected: str = Field(pattern=r"\S")


class Variants(BaseModel):
    variants: list[Variant] = Field(max_length=3)


class RepairDecision(BaseModel, extra="forbid"):
    apply: bool = Field(strict=True)
    reason: str = Field(min_length=1, max_length=500)


class CallReview(RepairDecision):
    valid_public_api: bool = Field(strict=True)
    justified_expectation: bool = Field(strict=True)
    internal_failure: bool = Field(strict=True)
    related_to_diff: bool = Field(strict=True)
    preserves_intent: bool = Field(strict=True)


FinalReply = TypeVar("FinalReply", Findings, Verification, Exploration, Variants, RepairDecision, CallReview)

TEST_RULES = (
    "文件名 test_case.py，node_id 为 test_case.py::函数名。"
    "按 execution_context 中两版共有的环境编写用例。源码和测试目录只读，临时文件写到 /tmp。"
    "repository_tests 是仓库测试目录，仅当它出现在 import_roots 中才已加入模块搜索路径。"
    "引用仓库测试模块时按实际挂载位置导入，不从生成用例的 __file__ 推算源码路径。"
    "函数末尾用一条 assert 验证旧版契约，assertion_line 为其行号（从 1 起）。"
    "提交前检查测试能否在独立 pytest 环境中运行，包括必要的框架初始化、模块导入、对象构造及前置数据准备，确保能够执行到目标操作。"
    "验证测试框架或 CLI 退出行为时，外层测试用 sys.executable 和 subprocess.run 运行临时脚本，"
    "捕获退出码和输出，断言失败时显示输出。"
    "多行 Python 子脚本优先用原始字符串，核对引号、换行和反斜杠转义，确保展开后可解析。"
)


class ModelError(Exception):
    """表示模型配置、预算、响应或会话失败。"""


class ReplyFormatError(ModelError):
    """表示已收到模型回复，但其 JSON 内容未通过当前会话的校验。"""

    def __init__(self, message: str, *, content: str | None = None):
        """保留校验失败的正文，供显式启用的本地调试使用。"""
        super().__init__(message)
        self.content = content


class CandidateTruncated(ReplyFormatError):
    """表示候选回复达到输出上限，无法作为完整候选结果使用。"""


class Usage(BaseModel):
    prompt_tokens: int = Field(ge=1)
    completion_tokens: int = Field(ge=0)


class RequestDiagnostic(BaseModel):
    model: str
    thinking: Literal["enabled", "disabled"] | None
    max_tokens: int
    finish_reason: str | None = None
    usage: Usage | None = None
    validation_error: Literal["empty_content", "invalid_json", "schema_mismatch"] | None = None
    invalid_fields: list[str] = Field(default_factory=list)
    candidate_stage: CandidateStage | None = None
    candidate_trigger: str | None = None
    candidate_count: int | None = None


def _input_reservation(messages: list[dict[str, str]]) -> int:
    """按 UTF-8 字节数估算请求输入和消息包装的预算。"""
    return sum(len(message["content"].encode()) + 32 for message in messages) + 32


@dataclass
class ModelClient:
    endpoint: str
    name: str
    key: str = field(repr=False)
    budget: int
    input_tokens: int = 0
    output_tokens: int = 0
    thinking: Literal["enabled", "disabled"] = "enabled"
    max_output_tokens: int = DEFAULT_OUTPUT_TOKENS
    # 批量评测用 replace(config) 创建客户端，每次运行需要独立的请求记录。
    requests: list[RequestDiagnostic] = field(default_factory=list, init=False)

    @classmethod
    def from_env(cls) -> "ModelClient":
        """从宿主环境读取模型地址、凭证和每次审查共享的预算。"""
        endpoint = os.getenv("PR_MODEL_URL", "")
        name = os.getenv("PR_MODEL_NAME", "")
        if not endpoint.startswith("https://") or not name:
            raise ModelError("请配置 HTTPS 地址 PR_MODEL_URL 和模型 PR_MODEL_NAME")
        flash = name == "deepseek-flash" and endpoint.rstrip("/") in DEEPSEEK_ENDPOINTS
        default_budget = FLASH_PR_BUDGET if flash else DEFAULT_PR_TOKEN_BUDGET
        default_output = FLASH_MAX_OUTPUT if flash else DEFAULT_OUTPUT_TOKENS
        try:
            budget = int(os.getenv("PR_TOKEN_BUDGET", str(default_budget)))
        except ValueError as error:
            raise ModelError("PR_TOKEN_BUDGET 需要正整数") from error
        if budget < 1:
            raise ModelError("PR_TOKEN_BUDGET 需要正整数")
        thinking = os.getenv("PR_DEEPSEEK_THINKING", "enabled")
        if thinking not in ("enabled", "disabled"):
            raise ModelError("PR_DEEPSEEK_THINKING 需要 enabled 或 disabled")
        try:
            max_output = int(os.getenv("PR_MAX_OUTPUT_TOKENS", str(default_output)))
        except ValueError as error:
            raise ModelError("PR_MAX_OUTPUT_TOKENS 需要正整数") from error
        if max_output < 1:
            raise ModelError("PR_MAX_OUTPUT_TOKENS 需要正整数")
        if flash:
            max_output = min(max_output, FLASH_MAX_OUTPUT)
        return cls(endpoint, name, os.getenv("PR_MODEL_KEY", ""), budget,
                   thinking=thinking, max_output_tokens=max_output)

    def available_output(self, messages: list[dict[str, str]]) -> int:
        """扣除已用额度和保守估算的本次输入开销，返回可用的输出额度。"""
        return self.budget - self.input_tokens - self.output_tokens - _input_reservation(messages)

    def complete(self, messages: list[dict[str, str]], schema: TypeAdapter, *, output_cap: int | None = None,
                 timeout_s: int = 90, thinking: Literal["disabled"] | None = None):
        """记录实际发送的参数与服务端计量，并按会话结构校验回复。"""
        remaining = self.budget - self.input_tokens - self.output_tokens
        limit = min(self.max_output_tokens, self.available_output(messages))
        if output_cap is not None:
            limit = min(limit, output_cap)
        if limit < 1:
            raise ModelError("模型 Token 预算不足")
        payload = {"model": self.name, "messages": messages, "max_tokens": limit,
                   "response_format": {"type": "json_object"}}
        if self.endpoint.rstrip("/") in DEEPSEEK_ENDPOINTS:
            payload["thinking"] = {"type": thinking or self.thinking}
        headers = {"Content-Type": "application/json"}
        request = Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
        if self.key:
            request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        if self.name == "deepseek-flash" and self.endpoint.rstrip("/") in DEEPSEEK_ENDPOINTS:
            # 思考与正文共享输出额度，非流式连接需要等待整个回复。
            timeout_s = max(timeout_s, 600)
        diagnostic = RequestDiagnostic(model=self.name, max_tokens=limit,
                                       thinking=payload.get("thinking", {}).get("type"))
        self.requests.append(diagnostic)
        try:
            with urlopen(request, timeout=timeout_s) as response:
                data = json.load(response)
            choices = data.get("choices") if isinstance(data, dict) else None
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                reason = choices[0].get("finish_reason")
                diagnostic.finish_reason = reason if isinstance(reason, str) else None
            usage = Usage.model_validate(data["usage"])
            diagnostic.usage = usage
            self.input_tokens += usage.prompt_tokens
            self.output_tokens += usage.completion_tokens
            if usage.prompt_tokens + usage.completion_tokens > remaining:
                raise ModelError("服务端计量超出模型 Token 预算")
            content = data["choices"][0]["message"].get("content")
            if content is None or (isinstance(content, str) and not content.strip()):
                diagnostic.validation_error = "empty_content"
                raise ReplyFormatError("模型回复正文为空", content=content)
            try:
                return schema.validate_json(content)
            except ValidationError as error:
                issues = error.errors(include_input=False, include_context=False, include_url=False)
                if any(issue["type"] == "json_invalid" for issue in issues):
                    diagnostic.validation_error = "invalid_json"
                    raise ReplyFormatError("模型回复正文不是合法 JSON", content=content) from error
                diagnostic.validation_error = "schema_mismatch"
                diagnostic.invalid_fields = list(dict.fromkeys(
                    ".".join(map(str, issue["loc"])) or "$" for issue in issues
                ))
                raise ReplyFormatError("模型回复不符合要求的 JSON 结构", content=content) from error
        except HTTPError as error:
            raise ModelError(f"模型服务 HTTP {error.code}") from error
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as error:
            raise ModelError("模型调用失败或返回格式无效") from error


def _recover_excerpt(error: ReplyFormatError) -> ReadExcerpt | None:
    """从拼接回复开头恢复一个字段完整的读取对象，忽略后续文本。"""
    try:
        value, _ = json.JSONDecoder().raw_decode((error.content or "").lstrip())
        if isinstance(value, dict) and set(value) == {"revision", "path", "start_line"}:
            return ReadExcerpt.model_validate(value, strict=True)
    except ValueError:
        pass
    return None


def _session(pair: RevisionPair, model: ModelClient, instruction: str, data: dict,
             final: type[FinalReply], allow_read: bool,
             history: list[dict[str, str]] | None = None, *, excerpt_reads: bool = False,
             retry_format: bool = True, reserve_final: bool = False,
             recover_candidate_reads: bool = False) -> FinalReply:
    """在角色会话中处理读取请求，并在允许时恢复候选阶段的格式错误。"""
    # 单会话需要给测试生成保留预算，整份大文件可能让下一次请求超过上限。
    read_type = ReadExcerpt if excerpt_reads else ReadFile
    schema = TypeAdapter(final | read_type if allow_read else final)
    base_instruction = instruction
    if allow_read:
        if excerpt_reads:
            instruction += ('优先用 diff 推演。需补充上下文时按 diff 行号读取，返回 '
                            '{"revision":"after","path":"相对路径","start_line":起始行}，每次最多 100 行。')
        else:
            instruction += '读取文件时直接返回 {"revision":"after","path":"相对路径"}，每次一个文件。'
    instruction += "返回对象本身，顶层不要用类型名称包装。"
    system = SYSTEM_PREFIX + instruction + json.dumps(schema.json_schema(), ensure_ascii=False)
    messages = [] if history is None else history
    if not messages:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": json.dumps(data, ensure_ascii=False)})
    retried_format = False
    final_only = False
    if reserve_final:
        final_schema = TypeAdapter(final)
        final_system = {
            "role": "system",
            "content": SYSTEM_PREFIX + base_instruction
            + "立即根据已有信息提交最终结果。源码读取已关闭。返回对象本身，顶层不要用类型名称包装。"
            + json.dumps(final_schema.json_schema(), ensure_ascii=False),
        }
    while True:
        output_cap = None
        request_messages, request_schema = messages, schema
        if reserve_final:
            final_messages = [final_system, *messages[1:]]
            # 每次调用都要重发历史，预留最终请求的输入以及完整的输出上限。
            output_cap = model.available_output(messages) - _input_reservation(final_messages) - model.max_output_tokens
            final_only = final_only or output_cap <= 0
            if final_only:
                request_messages, request_schema = final_messages, final_schema
                output_cap = None
        try:
            if output_cap is None:
                result = model.complete(request_messages, request_schema)
            else:
                result = model.complete(request_messages, request_schema, output_cap=output_cap)
        except ReplyFormatError as error:
            result = None
            if recover_candidate_reads and not final_only:
                diagnostic = model.requests[-1]
                if (allow_read and excerpt_reads and diagnostic.finish_reason == "stop"
                        and diagnostic.validation_error == "invalid_json"):
                    result = _recover_excerpt(error)
                elif diagnostic.validation_error == "empty_content" and (reserve_final or not allow_read):
                    # 两组空白都可再提交一次候选，读取组使用预留额度和已取得的片段。
                    final_only = True
                    continue
            if result is None:
                if retried_format or not retry_format:
                    raise
                retried_format = True
                correction = {"role": "user", "content": "上一条回复未通过 JSON 校验。请按系统给出的顶层对象结构重新回答。"}
                if reserve_final and not final_only and (
                    model.available_output([*final_messages, correction]) < model.max_output_tokens
                ):
                    final_only = True
                    continue
                messages.append(correction)
                continue
        if isinstance(result, final):
            if history is not None:
                messages.append({"role": "assistant", "content": result.model_dump_json()})
            return result
        if final_only or not allow_read or not isinstance(result, ReadFile):
            raise ModelError("模型返回了当前模式不支持的请求")
        try:
            content = read_context(pair, result.revision, result.path)
            if isinstance(result, ReadExcerpt):
                start = result.start_line - 1
                lines = content.splitlines()
                content = "\n".join(lines[start:start + 100])
                if not content and start >= len(lines):
                    content = f"文件在第 {len(lines)} 行结束"
        except SourceError as error:
            content = f"读取失败：{error}"
        exchange = [{"role": "assistant", "content": result.model_dump_json()},
                    {"role": "user", "content": json.dumps({"file_result": content}, ensure_ascii=False)}]
        if reserve_final and model.available_output([*final_messages, *exchange]) < model.max_output_tokens:
            # 源码片段也会占用最终请求的输入额度，放不下时保留已有上下文。
            final_only = True
            continue
        messages.extend(exchange)


def _diff_chunks(diff: str) -> list[str]:
    """沿文件或完整 hunk 的边界拆分 diff，保留原始路径、行号及上下文。"""
    target = max(1, (len(diff) + 2) // 3)
    chunks: list[str] = []
    units: list[str] = []
    for section in re.split(r"(?m)(?=^diff --git )", diff):
        if not section:
            continue
        header, *hunks = re.split(r"(?m)(?=^@@ )", section)
        if len(section) > target and len(hunks) > 1:
            units.extend(header + hunk for hunk in hunks)
        else:
            units.append(section)
    for unit in units:
        if chunks and len(chunks[-1]) + len(unit) <= target:
            chunks[-1] += unit
        else:
            chunks.append(unit)
    return chunks


def _candidate_findings(model: ModelClient, instruction: str, data: dict, *, reserve_test: bool,
                        context_bytes: int = 0) -> Findings:
    """处理候选截断，直连 Flash 分块时沿用原思考配置和预算。"""
    schema = TypeAdapter(Findings)
    suffix = "返回对象本身，顶层不要用类型名称包装。" + json.dumps(schema.json_schema(), ensure_ascii=False)
    def prepare(payload: dict, guidance: str = "") -> list[dict[str, str]]:
        """为完整、分块或汇总请求构造相同结构的消息。"""
        return [{"role": "system", "content": SYSTEM_PREFIX + instruction + guidance + suffix},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]

    messages = prepare(data)
    full_input_budget = _input_reservation(messages)
    flash = model.name == "deepseek-flash" and model.endpoint.rstrip("/") in DEEPSEEK_ENDPOINTS
    adaptive = flash and model.max_output_tokens == FLASH_MAX_OUTPUT

    def request(prompt: list[dict[str, str]], stage: CandidateStage, trigger: str,
                reserve: int = 0) -> Findings:
        """在保留后续额度的前提下请求一次，并拒绝截断的候选列表。"""
        # Flash 的最大输出很大，分块和汇总按剩余预算限流，避免预留多个最大请求后无法发起分块。
        reserved_output = DEFAULT_OUTPUT_TOKENS if adaptive else model.max_output_tokens
        test_budget = full_input_budget + context_bytes + reserved_output if reserve_test else 0
        available = model.available_output(prompt) - test_budget - reserve
        if available < (1 if adaptive else model.max_output_tokens):
            raise ModelError("模型 Token 预算不足，无法执行完整候选分析")
        request_count = len(model.requests)
        try:
            options = {"thinking": "disabled"} if stage == "no_thinking" else {}
            if adaptive:
                options["output_cap"] = min(available, model.max_output_tokens)
            findings = model.complete(prompt, schema, timeout_s=600, **options)
        except ReplyFormatError as error:
            if len(model.requests) > request_count and model.requests[-1].finish_reason == "length":
                raise CandidateTruncated("候选回复达到单次输出上限") from error
            raise
        finally:
            if len(model.requests) > request_count:
                diagnostic = model.requests[-1]
                diagnostic.candidate_stage = stage
                diagnostic.candidate_trigger = trigger
        if len(model.requests) > request_count and diagnostic.finish_reason == "length":
            raise CandidateTruncated("候选回复达到单次输出上限")
        if not isinstance(findings, Findings):
            raise ModelError("模型返回了当前模式不支持的请求")
        if len(model.requests) > request_count:
            diagnostic.candidate_count = len(findings.candidates)
        return findings

    focus = ("补查公开调用者和跨调用状态。追踪谁持有改动涉及的对象、何时清理或改变它，"
             "以及后续哪个公开操作会继续使用它。对默认路径及合法边界输入各比较旧版和新版。")
    first_request = len(model.requests)
    try:
        try:
            return request(messages, "full", "initial")
        except CandidateTruncated:
            raise
        except ModelError as error:
            if not isinstance(error, ReplyFormatError) and not isinstance(error.__cause__, TimeoutError):
                raise
            return request(messages, "full", "timeout" if isinstance(error.__cause__, TimeoutError) else "format")
    except CandidateTruncated as error:
        last_error: ModelError = error

    # 客户端仅服务当前 PR，已用 Token 保留在新的总预算中。
    if not flash and (model.budget == DEFAULT_PR_TOKEN_BUDGET or model.max_output_tokens == DEFAULT_OUTPUT_TOKENS):
        if model.budget == DEFAULT_PR_TOKEN_BUDGET:
            model.budget *= 2
        if model.max_output_tokens == DEFAULT_OUTPUT_TOKENS:
            model.max_output_tokens *= 2
        try:
            return request(messages, "full", "raised_limits")
        except CandidateTruncated as error:
            last_error = error

    can_disable = (not flash and len(model.requests) > first_request
                   and model.requests[first_request].thinking == "enabled")
    # 分块预算只使用扣除测试、一轮汇总及第三级完整请求后的余额。
    reserve_fallback = full_input_budget + model.max_output_tokens if can_disable else 0
    chunks = _diff_chunks(data["diff"])
    if len(chunks) < 2:
        if can_disable:
            return request(messages, "no_thinking", "unsplittable")
        raise last_error

    merge = "结合完整 diff 和各块候选补查同一行为在不同文件中的调用链，按实际触发场景去重。" + focus
    collected: list[Candidate] = []
    failed = 0
    for chunk in chunks:
        draft = prepare({**data, "chunk_candidates": [c.model_dump(exclude={"test"}) for c in collected],
                         "unavailable_chunks": len(chunks)}, merge)
        merge_output = DEFAULT_OUTPUT_TOKENS if adaptive else model.max_output_tokens
        reserve_merge = _input_reservation(draft) + merge_output
        prompt = prepare({"diff": chunk}, "这是完整 diff 的一部分。分析本块的行为变化、调用者和相关契约。" + focus)
        try:
            collected.extend(request(prompt, "chunk", "length", reserve_merge + reserve_fallback).candidates)
        except ModelError:
            failed += 1
    prompt = prepare({**data, "chunk_candidates": [c.model_dump(exclude={"test"}) for c in collected],
                      "unavailable_chunks": failed}, merge)
    try:
        combined = request(prompt, "merge", "chunk_review", reserve_fallback)
    except ModelError as error:
        if collected:
            # 汇总失败时保留已经通过校验的候选，去掉分块之间完全相同的触发场景。
            unique = {(c.path, " ".join(c.trigger.split()).casefold()): c for c in collected}
            return Findings(candidates=list(unique.values()))
        last_error = error
        fallback_trigger = "merge_failed"
    else:
        if combined.candidates or not failed:
            return combined
        last_error = ModelError("部分 diff 块分析失败，汇总未确认候选")
        fallback_trigger = "incomplete_chunks"
    if can_disable:
        return request(messages, "no_thinking", fallback_trigger)
    raise last_error


def review(pair: RevisionPair, mode: Mode, model: ModelClient, *,
           context: ExecutionContext | None = None) -> list[Candidate]:
    """独立分析 diff，仅在生成测试的请求中附带双版本执行环境。"""
    test_rules = TEST_RULES
    data = {"diff": pair.diff}
    instruction = '逐个列出可疑行为，未发现候选时返回 {"candidates":[]}。'
    instruction += (
        "先从旧版公开入口及其转发的参数识别调用者原本可以选择的路径。"
        "对每处移动的初始化、转换或校验，分别代入默认值和能改变执行路径的合法非默认值，"
        "追踪同一输入在两版实际经过的实现，检查原有步骤是否仍会执行。"
        "当局部功能的修复改动了共享组件时，区分该修复直接服务的调用者与其他使用同一组件的调用者。"
        "沿后者的公开入口检查原有契约，优先验证这次改动意外影响的正常使用场景。"
        "检查候选使用的公开 API、对象构造方式及参数组合，排除已有证据表明不合法或无法到达改动位置的调用。"
        "对于仅凭 diff 无法确认的细节，允许保留合理假设，交由后续测试验证。"
        "只保留能描述具体行为差异的候选：trigger 写调用方式和输入，"
        "expected 写旧版在该调用下可观察到的结果，suspected 写新版的不同结果及代码依据。"
        "两版结果一致或已排除的猜测从 candidates 中移除。"
    )
    if mode == "single":
        instruction += (
            "为每个候选写最小 pytest：按 trigger 调用公开入口，保留触发差异所需的参数，"
            "选择旧版能够正常结束的输入，或明确捕获旧版预期的异常；"
            "核对源码和 assertion_line，无法验证时将 test 设为 null。"
        ) + test_rules
    else:
        instruction += (
            "列出最多三个不同的、证据最充分的行为场景。"
            "分别写清调用者、触发所需的输入或顺序、旧版可见结果、新版疑似症状和对应的 diff 依据。test 留空。"
        )
    if mode == "single":
        if context:
            data["execution_context"] = context.test_input()
        return _session(pair, model, instruction, data, Findings, allow_read=False).candidates

    candidates = _candidate_findings(model, instruction, data, reserve_test=mode == "dual",
                                     context_bytes=context.input_bytes() if context else 0).candidates
    for candidate in candidates:
        candidate.test = None
    if mode == "dual" and candidates:
        # 每条候选独立生成用例，避免其他候选及用例进入当前提示词。
        for candidate in candidates:
            data = {"diff": pair.diff, "candidate": candidate.model_dump(exclude={"test"})}
            if context:
                data["execution_context"] = context.test_input()
            result = _session(pair, model, '为当前候选编写一条最小 pytest，返回 {"test":用例对象}；'
                              '无法生成时返回 {"test":null}。' + test_rules,
                              data, Verification, allow_read=False)
            candidate.test = result.test
    return candidates


ScenarioReply = TypeVar("ScenarioReply", PublicScenarios, Variants)


def _scenario_request(model: ModelClient, instruction: str, data: dict, final: type[ScenarioReply],
                      *, context_bytes: int = 0) -> ScenarioReply:
    """为零候选分支发送一次独立请求，记录阶段并拒绝截断回复。"""
    schema = TypeAdapter(final)
    messages = [
        {"role": "system", "content": SYSTEM_PREFIX + instruction + json.dumps(schema.json_schema(), ensure_ascii=False)},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]
    cap = model.max_output_tokens
    if final is PublicScenarios:
        # 枚举和测试均需重发完整 diff，按候选阶段的方式估算一轮测试开销。
        reserve = _input_reservation(messages) + context_bytes + min(DEFAULT_OUTPUT_TOKENS, cap)
        cap = min(cap, model.available_output(messages) - reserve)
        if cap < 1:
            raise ModelError("模型 Token 预算不足，无法枚举公开场景并预留测试生成额度")
    start = len(model.requests)
    try:
        result = model.complete(messages, schema, output_cap=cap)
    finally:
        if len(model.requests) > start:
            diagnostic = model.requests[-1]
            diagnostic.candidate_stage = "public_scenarios" if final is PublicScenarios else "scenario_tests"
            diagnostic.candidate_trigger = "empty_candidates"
    if len(model.requests) > start and diagnostic.finish_reason == "length":
        raise ModelError("公开场景或测试回复达到单次输出上限")
    return result


def explore_empty_findings(pair: RevisionPair, model: ModelClient, *,
                           context: ExecutionContext | None = None) -> PublicScenarios:
    """仅用完整 diff 独立枚举公开调用，并为一次批量测试生成预留预算。"""
    instruction = (
        "从调用者角度枚举最多五种互不等价的合法公开用法，先不要写测试或判断是否存在回归。"
        "path 和 line 指向改动位置，trigger 写具体调用、参数与顺序，rationale 解释如何经过改动及为何值得验证。"
        "考虑合法边界输入、前序操作留下的状态、后续消费结果的操作及其组合。"
        "即使暂时无法推断两版差异也可保留。不得伪造内部状态或替换私有实现。无合适用法时返回空数组。"
    )
    # 环境只计入下一次生成用例的预算，枚举阶段仍仅接收 diff。
    return _scenario_request(model, instruction, {"diff": pair.diff}, PublicScenarios,
                             context_bytes=context.input_bytes() if context else 0)


def generate_scenario_tests(pair: RevisionPair, scenarios: PublicScenarios, model: ModelClient, *,
                            context: ExecutionContext | None = None) -> Variants:
    """为零候选后枚举的公开场景批量生成独立测试与执行前预测。"""
    instruction = (
        "从 scenarios 选最多三个路径不同的场景，按给定 scenario_id 各写一条独立的最小 pytest。"
        "实际调用指定公开接口，核对前置数据与参数，不得修改被测源码、替换私有实现或伪造内部状态。"
        "expected 写旧版应有的可观察结果并据此断言，suspected 写结合 diff 值得检查的行为偏差，"
        "不要求事先确定新版会失败，不得编造实测结果。无法构造的场景可跳过，均无法构造时返回空数组。"
    ) + TEST_RULES
    data = {"diff": pair.diff, "scenarios": dict(enumerate(scenarios.model_dump()["scenarios"], 1))}
    if context:
        data["execution_context"] = context.test_input()
    return _scenario_request(model, instruction, data, Variants)


def enumerate_scenarios(pair: RevisionPair, candidate: Candidate, before: RunResult,
                        after: RunResult, model: ModelClient) -> Exploration:
    """结合双版本结果和条件间的相互影响，枚举最多五种不同的公开使用方式。"""
    if after.outcome == "target_assertion_failed":
        context = (
            "原用例在旧版通过，新版在目标断言失败。根据已有证据探索同一改动影响的其他使用场景。"
            "区分实际观察到的失败和推测的原因，优先考虑让关键变量产生不同取值的公开用法，"
            "或同一改动影响的其他调用者。不要只换名称或复述已复现的场景。"
        )
    else:
        context = "原用例在两版均通过。"
    instruction = context + (
        "只探索当前候选的使用场景，先不要写测试。"
        "在 same_value 中引用 diff 解释改动依赖的假设、关键变量及原用例覆盖的取值。"
        "从调用者可选择的输入、对象构造、声明形式或调用顺序中，找出能改变关键变量的条件。"
        "除当前调用的输入边界外，还要考虑此前的公开操作给对象留下的状态，以及后续调用如何使用结果。"
        "若 diff 支持两个条件共同影响改动行为，优先组合这两个条件，"
        "并说明为什么单独改变其中一个条件可能无法暴露问题。"
        "在 scenarios 按相关性列出最多五种互不等价且区别于原用例的合法公开用法。"
        "每项写出具体调用或声明、它如何到达改动行、取值可能如何变化以及调用者可观察的结果。"
        "优先覆盖不同取值或执行路径，避免只替换参数值却反复验证同一种行为。"
        "允许保留待实测的推测，不能因尚未证实会失败就排除该用法。"
        "不得替换私有实现、伪造内部状态或改动被测源码。无合适用法时返回空数组并说明原因。"
    )
    data = {"diff": pair.diff, "candidate": candidate.model_dump(include={
        "path", "line", "trigger", "expected", "suspected"}),
        "test": candidate.test.model_dump(),
        "before": before.model_dump(), "after": after.model_dump()}
    return _session(pair, model, instruction, data, Exploration, allow_read=False, retry_format=False)


def generate_variants(pair: RevisionPair, candidate: Candidate, scenarios: list[str],
                      model: ModelClient, *, context: ExecutionContext | None = None) -> Variants:
    """为最多三个场景分别预测旧版契约和新版风险，并批量生成对应测试。"""
    instruction = (
        "从 scenarios 中选最多三个最能改变关键变量且路径不同的场景，scenario_id 使用给出的编号。"
        "每个编号只用一次，每条变体都从原用例出发，只改变所选使用条件。"
        "逐条根据当前场景的实际输入独立推导 expected 和 suspected，不能直接沿用初始候选的预测。"
        "expected 写出旧版应有的可观察结果，具体值随输入推导，与该测试的目标断言一致。"
        "suspected 结合 diff 说明该场景下新版哪个调用可能出现何种可验证的异常或行为偏差，"
        "不要把推测写成实测结果，也不要编造异常消息。"
        "在真正运行的代码中实现该调用，逐条核对实际执行路径，不能只改测试名、文件名或注释。"
        "保留原有公开行为契约和目标断言的含义，每条用例可单独执行。"
        "不得修改被测源码、伪造内部状态、替换私有方法或改变预期来制造失败。"
        "无法构造的场景可跳过，均无法构造时返回空数组。"
    ) + TEST_RULES
    data = {"diff": pair.diff, "candidate": candidate.model_dump(include={
        "path", "line", "trigger", "expected", "suspected"}),
        "test": candidate.test.model_dump(),
        "scenarios": dict(enumerate(scenarios, start=1))}
    if context:
        data["execution_context"] = context.test_input()
    return _session(pair, model, instruction, data, Variants, allow_read=False, retry_format=False)
