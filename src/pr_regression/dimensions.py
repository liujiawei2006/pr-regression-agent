"""在独立提取的取值上构造有限组合，保留枚举和选择依据。"""

from collections import Counter
from itertools import combinations
from random import Random
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_core import from_json

Binding = Literal["prior", "consumer", "none"]
Dependency = Literal["uses_result", "state_only", "none"]


class DimensionValue(BaseModel, extra="forbid"):
    id: str = Field(pattern=r"^\w{1,32}$")
    dimension: Literal["prior_operation", "object_state", "input_boundary", "consumer",
                       "lifecycle", "call_order", "execution_path"]
    value: str = Field(pattern=r"\S")
    requires: list[str] = Field(default_factory=list, max_length=2)
    excludes: list[str] = Field(default_factory=list, max_length=28)


class Interaction(BaseModel, extra="forbid"):
    value_ids: list[str] = Field(min_length=2, max_length=3)
    reason: str = Field(pattern=r"\S")


class Dimensions(BaseModel, extra="forbid"):
    same_value: str = ""
    values: list[DimensionValue] = Field(max_length=28)
    interactions: list[Interaction] = Field(max_length=12)
    data_setup: str = ""

    @model_validator(mode="after")
    def validate_ids(self) -> "Dimensions":
        """校验编号和跨维度引用，并标明需要纠正的具体取值或交互。"""
        axes = {v.id: v.dimension for v in self.values}
        if len(axes) != len(self.values):
            duplicates = {v.id for v in self.values if sum(item.id == v.id for item in self.values) > 1}
            raise ValueError(f"取值编号重复：{sorted(duplicates)}")
        for v in self.values:
            refs = set(v.requires + v.excludes)
            if v.id in refs or not refs <= axes.keys() or set(v.requires).intersection(v.excludes):
                raise ValueError(f"取值 {v.id} 的依赖或互斥关系无效，检查自引用、未知编号和冲突")
        for index, interaction in enumerate(self.interactions):
            ids = interaction.value_ids
            if not set(ids) <= axes.keys() or len({axes[i] for i in ids}) != len(ids):
                raise ValueError(f"interactions[{index}] 须引用不同维度的已有取值：{ids}")
        return self


def check_dimension_correction(raw: str, corrected: Dimensions) -> Dimensions:
    """核对纠错前可恢复的取值和关系，阻止用新条件替换错误引用。"""
    try:
        original = from_json(raw, allow_partial=True)
    except ValueError:
        raise ValueError("无法恢复原维度，不能核对纠错语义") from None
    if not isinstance(original, dict) or not isinstance(original.get("values"), list):
        raise ValueError("缺少可核对的原始取值")
    rows = original["values"]
    if not all(isinstance(v, dict) and isinstance(v.get("id", ""), str) for v in rows):
        raise ValueError("原始取值编号不可核对")
    counts = Counter(v.get("id") for v in rows)
    ambiguous = {key for key, count in counts.items() if count > 1}
    remaining = {v.id: v for v in corrected.values}
    axes = {v.id: v.dimension for v in corrected.values}
    known = set(counts) & axes.keys()
    for old in rows:
        key = old.get("id")
        # 重复编号可重命名，但不能借此改写取值或把依赖转接到新编号。
        matches = [v for v in remaining.values()
                   if (not key or counts[key] > 1 or v.id == key)
                   and all(not old.get(k) or old[k] == getattr(v, k) for k in ("dimension", "value"))]
        if not matches:
            raise ValueError(f"纠错丢失或改变取值 {key}")
        item = remaining.pop(matches[0].id)
        for field in ("requires", "excludes"):
            refs = old.get(field, [])
            if not isinstance(refs, list) or not all(isinstance(i, str) for i in refs):
                raise ValueError(f"无法核对 {key}.{field}")
            if ambiguous.intersection(refs):
                raise ValueError(f"{key}.{field} 引用了重复编号，无法确认原依赖")
            # 只允许清除未知编号和自引用，不能猜测其真实指向。
            if set(getattr(item, field)) != (set(refs) & known) - {key}:
                raise ValueError(f"纠错改变 {key}.{field}，原引用 {refs}，新引用 {getattr(item, field)}")
    if remaining:
        raise ValueError(f"纠错新增取值 {sorted(remaining)}")

    edges = Counter(frozenset(i.value_ids) for i in corrected.interactions)
    broken = []
    interactions = original.get("interactions", [])
    if not isinstance(interactions, list):
        raise ValueError("无法核对原始交互")
    for old in interactions:
        ids = old.get("value_ids", []) if isinstance(old, dict) else []
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ValueError("无法核对原始交互编号")
        if ambiguous.intersection(ids):
            raise ValueError(f"交互引用了重复编号，无法确认原端点 {ids}")
        edge = frozenset(ids) & known
        if 2 <= len(ids) <= 3 and len({axes[i] for i in edge}) == len(ids):
            if not edges[edge]:
                raise ValueError(f"纠错丢失合法交互 {ids}")
            edges[edge] -= 1
        else:
            broken.append(edge)
    # 非法三元交互可以缩减为合法子集，不能换入原交互之外的端点。
    for edge in edges.elements():
        match = next((old for old in broken if edge <= old), None)
        if match is None:
            raise ValueError(f"纠错新增或替换交互 {sorted(edge)}")
        broken.remove(match)
    return corrected


class Combination(BaseModel):
    value_ids: list[str]
    prerequisite_ids: list[str] = Field(default_factory=list)
    reason: str
    argument_binding: Binding = "none"


class ProposedScenario(BaseModel):
    combination_id: int = Field(strict=True, ge=1)
    path: str = Field(pattern=r"\S")
    line: int = Field(ge=1)
    trigger: str = Field(pattern=r"\S")
    rationale: str = Field(pattern=r"\S")
    data_setup: str
    prior_object_state: str = ""
    result_dependency: Dependency = "none"
    dependency_detail: str = ""
    argument_binding: Binding = "none"
    argument_detail: str = ""


class SkippedPath(BaseModel, extra="forbid"):
    combination_id: int = Field(strict=True, ge=1)
    result_dependency: Dependency
    kind: Literal["incompatible", "duplicate", "uncertain", "other"]
    reason: str = Field(pattern=r"\S")
    evidence_lines: list[Annotated[int, Field(strict=True, ge=1)]] = Field(max_length=8)


class Proposals(BaseModel):
    # 每个位置可分别核查两种结果依赖。
    scenarios: list[ProposedScenario] = Field(max_length=48)
    skipped: list[SkippedPath] = Field(default_factory=list, max_length=48)

    def check_paths(self, combinations: dict, checks: dict, line_count: int) -> "Proposals":
        """逐编号核对依赖路径、位置及跳过证据，避免遗漏和重复认领。"""
        seen = set()
        for item in [*self.scenarios, *self.skipped]:
            i = item.combination_id
            key = (i, item.result_dependency)
            if i not in combinations or key in seen:
                raise ValueError(f"未知编号或重复路径 {key}")
            if i in checks and item.result_dependency not in checks[i]:
                raise ValueError(f"组合 {i} 必须逐项核查 {checks[i]}")
            if isinstance(item, SkippedPath):
                if any(n > line_count for n in item.evidence_lines):
                    raise ValueError(f"组合 {i} 的证据超过 diff 总行数 {line_count}")
            elif item.argument_binding != combinations[i]["argument_binding"]:
                raise ValueError(f"组合 {i} 的参数位置应为 {combinations[i]['argument_binding']}")
            seen.add(key)
        missing = [(i, mode) for i, modes in checks.items() for mode in modes if (i, mode) not in seen]
        absent = sorted(set(combinations) - {i for i, _ in seen})
        if missing or absent:
            raise ValueError(f"缺少组合 {absent} 或依赖路径 {missing}，须给出场景或跳过原因")
        return self


RiskLevel = Annotated[int, Field(strict=True, ge=0, le=2)]


class InputRisk(BaseModel, extra="forbid"):
    id: str
    change: RiskLevel
    intent: RiskLevel
    indirect: RiskLevel
    compat: RiskLevel
    coverage: dict[str, RiskLevel]
    reason: str = Field(pattern=r"\S")
    test_evidence: str = Field(pattern=r"\S")


class ScenarioRiskScores(BaseModel, extra="forbid"):
    scores: list[InputRisk] = Field(max_length=28)

    def check_ids(self, inputs: dict, consumers: dict) -> "ScenarioRiskScores":
        """确保每个输入恰有一项评分且覆盖键严格等于消费编号集合。"""
        ids = [item.id for item in self.scores]
        if sorted(ids) != sorted(inputs):
            raise ValueError(f"评分未完整覆盖输入编号，期望 {sorted(inputs)}，收到 {ids}")
        for item in self.scores:
            if item.coverage.keys() != consumers.keys():
                raise ValueError(f"{item.id}.coverage 未完整覆盖消费编号，期望 {sorted(consumers)}，"
                                 f"收到 {sorted(item.coverage)}")
        return self


class ScenarioPlan(BaseModel):
    risk_ranked: bool = False
    dimensions: Dimensions | None = None
    combinations: list[Combination] = Field(default_factory=list)
    dependency_checks: dict[int, list[Dependency]] = Field(default_factory=dict)
    skipped: list[SkippedPath] = Field(default_factory=list)
    scenarios: list[ProposedScenario] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    selected_ids: list[int] = Field(default_factory=list)
    accepted_ids: list[int] = Field(default_factory=list)
    risk_scores: ScenarioRiskScores | None = None
    coverage_ranked_value_ids: list[list[str]] = Field(default_factory=list)

    def enumerate_bindings(self) -> None:
        """在排序后按业务步骤展开输入位置，前提中的操作也参与判断。"""
        axes = {v.id: v.dimension for v in self.dimensions.values}
        expanded = []
        for combo in self.combinations:
            kinds = {axes[i] for i in combo.value_ids + combo.prerequisite_ids}
            if "input_boundary" in kinds and kinds & {"prior_operation", "object_state", "consumer"}:
                # 位置只是假设，具体公开接口是否合法仍须核查。
                for binding in ("consumer", "prior"):
                    expanded.append(combo.model_copy(update={"argument_binding": binding}))
            else:
                expanded.append(combo)
        self.combinations = expanded

    def enumerate_dependencies(self) -> None:
        """为有前序操作或状态的组合保留原编号，分别核查两种消费方式。"""
        axes = {v.id: v.dimension for v in self.dimensions.values}
        self.dependency_checks = {}
        for index, combo in enumerate(self.combinations, 1):
            kinds = {axes[i] for i in combo.value_ids + combo.prerequisite_ids}
            if combo.argument_binding == "prior" or kinds & {"prior_operation", "object_state"}:
                self.dependency_checks[index] = ["uses_result", "state_only"]

    def test_inputs(self) -> dict[int, dict]:
        """按最终排名给前三个场景分配稳定编号，传递原条件而将数据准备单独交给测试生成。"""
        values = {v.id: v for v in self.dimensions.values}
        result = {}
        for index in self.selected_ids:
            scenario = self.scenarios[index - 1]
            combo = self.combinations[scenario.combination_id - 1]
            result[index] = {
                **scenario.model_dump(exclude={"combination_id"}),
                "conditions": {values[i].dimension: values[i].value for i in combo.value_ids},
                "prerequisites": {values[i].dimension: values[i].value for i in combo.prerequisite_ids},
                "interaction": combo.reason,
                "data_setup": scenario.data_setup or self.dimensions.data_setup,
            }
        return result

    def select(self, proposals: Proposals) -> None:
        """记录跳过路径，核对业务位置并按组合和结果依赖去重。"""
        self.skipped = proposals.skipped
        seen_ids, seen_calls = set(), set()
        for item in sorted(proposals.scenarios, key=lambda s: s.combination_id):
            index = item.combination_id
            call = " ".join(item.trigger.split())
            key = (index, item.result_dependency)
            if index > len(self.combinations):
                self.rejected.append(f"组合 {index} 越界")
            elif item.argument_binding != self.combinations[index - 1].argument_binding:
                self.rejected.append(f"组合 {index} 参数作用位置不符")
            elif item.argument_binding != "none" and not item.argument_detail.strip():
                self.rejected.append(f"组合 {index} 缺少参数作用依据")
            elif item.argument_binding == "prior" and not item.prior_object_state.strip():
                self.rejected.append(f"组合 {index} 缺少前序业务状态")
            elif item.result_dependency != "none" and not (item.prior_object_state.strip() and item.dependency_detail.strip()):
                self.rejected.append(f"组合 {index} 缺少前序状态或结果依赖依据")
            elif key in seen_ids or call in seen_calls:
                self.rejected.append(f"组合 {index} 或调用重复")
            elif len(self.scenarios) >= 5:
                self.rejected.append(f"组合 {index} 超过五个场景上限")
            else:
                seen_ids.add(key)
                seen_calls.add(call)
                self.scenarios.append(item)
        self.selected_ids = list(range(1, min(3, len(self.scenarios)) + 1))


def combination_pool(dimensions: Dimensions) -> dict[tuple[str, ...], Combination]:
    """生成满足依赖、互斥和维度约束的组合池。"""
    values = {v.id: v for v in dimensions.values}
    explicit = {frozenset(item.value_ids): item.reason for item in dimensions.interactions}
    pool = {}
    seen = set()
    # 共享一个取值的两条明确交互可以串成三元假设，不对其余维度做三重笛卡尔积。
    linked = {}
    for left, right in combinations([ids for ids in explicit if len(ids) == 2], 2):
        if len(left & right) == 1:
            linked.setdefault(left | right, f"关联假设：{explicit[left]}；{explicit[right]}")
    single_axis = len({v.dimension for v in values.values()}) == 1
    seeds = combinations(values, 1 if single_axis else 2)
    # 显式交互优先，等价时保留更完整的三元依据。
    for seed in [*sorted(explicit, key=len, reverse=True), *linked, *seeds]:
        ids = set(seed)
        # 必要前提随组合传递，但不占用三个独立取值的名额，也不增加覆盖分数。
        while required := {ref for i in ids for ref in values[i].requires} - ids:
            ids.update(required)
        if len({values[i].dimension for i in ids}) != len(ids):
            continue
        if any(ids.intersection(values[i].excludes) for i in ids):
            continue
        # 两个编号也可能描述同一取值，按完整条件去重。
        signature = frozenset((values[i].dimension, values[i].value.strip()) for i in ids)
        if signature in seen:
            continue
        seen.add(signature)
        key = tuple(i for i in values if i in seed)
        prerequisites = [i for i in values if i in ids and i not in seed]
        reason = explicit.get(frozenset(seed)) or linked.get(frozenset(seed), "")
        pool[key] = Combination(value_ids=list(key), prerequisite_ids=prerequisites, reason=reason)

    return pool


def build_combinations(dimensions: Dimensions) -> list[Combination]:
    """按交互依据和新增覆盖贪心选择最多十二组条件。"""
    values = {v.id: v for v in dimensions.values}
    single_axis = len({v.dimension for v in dimensions.values}) == 1
    pool = combination_pool(dimensions)
    ranked = []
    covered_pairs, covered_axes, covered_values = set(), set(), set()

    def score(ids: tuple[str, ...]) -> tuple:
        """优先有交互依据的组合，再覆盖尚未选择的取值对、维度对和边界值。"""
        pairs = set(combinations(ids, 2))
        axes = {frozenset((values[a].dimension, values[b].dimension)) for a, b in pairs}
        return (bool(pool[ids].reason), len(pairs - covered_pairs), len(axes - covered_axes),
                len(set(ids) - covered_values))

    while pool and len(ranked) < 12:
        ids = max(pool, key=score)
        combo = pool.pop(ids)
        if not combo.reason:
            combo.reason = "单维边界" if single_axis else "跨维度两两覆盖"
        ranked.append(combo)
        covered_values.update(ids)
        for a, b in combinations(ids, 2):
            covered_pairs.add((a, b))
            covered_axes.add(frozenset((values[a].dimension, values[b].dimension)))
    return ranked


def rank_risk_combinations(plan: ScenarioPlan, pool: dict[tuple[str, ...], Combination]) -> list[Combination]:
    """以 30 次覆盖搜索选出候选，再用五维风险及新增覆盖重排。"""
    axes = {value.id: value.dimension for value in plan.dimensions.values}
    inputs = {key for key, axis in axes.items() if axis == "input_boundary"}
    consumers = {key for key, axis in axes.items() if axis in ("consumer", "prior_operation")}
    derived = {key for key, axis in axes.items() if axis in ("object_state", "execution_path")}
    scores = {item.id: item for item in plan.risk_scores.scores} if plan.risk_scores else {}
    pairs = {key: set(combinations(key, 2)) for key in pool}
    axis_pairs = {key: {frozenset((axes[a], axes[b])) for a, b in pairs[key]} for key in pool}
    cross = {key: {(i, c) for i in inputs.intersection(key) for c in consumers.intersection(key)} for key in pool}
    points = {}
    chain = {key for key in pool if inputs.intersection(key) and set(key) <= inputs | derived}
    independent = {key for key in pool if len(set(key) - derived) >= 2}
    for key in pool:
        item = scores.get(next(iter(inputs.intersection(key)), ""))
        # 同一组合最多含一个消费方式和一个前序操作，取证据最强的覆盖值。
        covered = max((item.coverage[c] for c in consumers.intersection(key)), default=0) if item else 0
        points[key] = max(0, 4 * (item.change + item.indirect + item.compat) - 3 * (item.intent + covered)) if item else 0

    def shortlist(order):
        """按去冗余、独立条件及原覆盖准则生成一份候选列表。"""
        remaining = dict.fromkeys(order)
        covered, seen_axes, seen = set(), set(), set()
        result = []
        while remaining and len(result) < 12:
            def score(key):
                """计算添加一个组合的增量覆盖与优先级。"""
                new_pairs = pairs[key] - covered
                return (key not in chain and bool(new_pairs), key in independent, bool(pool[key].reason),
                        len(new_pairs), len(axis_pairs[key] - seen_axes), len(set(key) - seen))

            best = max(remaining, key=score)
            del remaining[best]
            covered.update(pairs[best])
            seen_axes.update(axis_pairs[best])
            seen.update(best)
            result.append(best)
        return result

    def reorder(order, risk):
        """按新增交叉覆盖重排，风险分可参与最终排序。"""
        remaining = list(order)
        covered, result = set(), []
        while remaining:
            best = max(remaining, key=lambda key: 24 * len(cross[key] - covered) + (points[key] if risk else 0))
            remaining.remove(best)
            covered.update(cross[best])
            result.append(best)
        return result

    def objective(order):
        """按前 3、前 5 和前 12 的交叉覆盖择优。"""
        return sum(w * len(set().union(*(cross[key] for key in order[:k])))
                   for k, w in ((3, 5), (5, 3), (12, 2)))

    order = list(pool)
    trials = [reorder(shortlist(order), False)]
    for seed in range(1000, 1029):
        trials.append(reorder(shortlist(Random(seed).sample(order, len(order))), False))
    winner = max(trials, key=objective)
    plan.coverage_ranked_value_ids = [list(key) for key in winner]
    result = []
    for key in reorder(winner, True):
        combo = pool[key]
        reason = combo.reason or ("单维边界" if len(set(axes.values())) == 1 else "跨维度两两覆盖")
        result.append(combo.model_copy(update={"reason": reason}))
    return result
