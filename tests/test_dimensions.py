import json
from itertools import combinations

import pytest
from pydantic import ValidationError

from pr_regression.dimensions import Dimensions, Proposals, ScenarioPlan, build_combinations, check_dimension_correction


VALUES = [
    dict(id="a", dimension="prior_operation", value="open()"),
    dict(id="b", dimension="input_boundary", value="空字符串"),
    dict(id="c", dimension="consumer", value="read()"),
    dict(id="d", dimension="lifecycle", value="重新创建"),
]
INTERACTIONS = [
    dict(value_ids=["a", "b"], reason="打开后允许空输入"),
    dict(value_ids=["b", "c"], reason="读取会消费缓冲的空输入"),
]


def test_pairwise_only_and_bounded():
    """验证无依赖时只做跨维度两两组合，取值多时保留十二组且顺序可复现。"""
    plain = Dimensions(values=VALUES, interactions=[])
    assert {tuple(c.value_ids) for c in build_combinations(plain)} == set(combinations("abcd", 2))
    values = [dict(v, id=f"{v['id']}{i}", value=f"{v['value']}{i}") for v in VALUES for i in range(7)]
    many = Dimensions(values=values, interactions=[])
    ranked = build_combinations(many)
    assert ranked == build_combinations(many) and len(ranked) == 12
    assert all(len({key[0] for key in item.value_ids}) == 2 for item in ranked)
    assert len({tuple(i[0] for i in c.value_ids) for c in ranked[:6]}) == 6


def test_triple_link_and_conflicts():
    """验证关联取值产生三条件假设，单向互斥同时排除冲突的二元和三元组合。"""
    linked = Dimensions(values=VALUES, interactions=INTERACTIONS)
    ranked = build_combinations(linked)
    assert ranked[0].value_ids == ["a", "b", "c"] and "关联假设" in ranked[0].reason
    assert all(len(c.value_ids) == 2 for c in ranked[1:])
    conflict = Dimensions(values=[dict(VALUES[0], excludes=["c"]), *VALUES[1:]], interactions=INTERACTIONS)
    assert all(not {"a", "c"} <= set(c.value_ids) for c in build_combinations(conflict))


def test_prerequisite_closure_and_deduplication():
    """验证对象状态必须带上形成它的前序操作，显式三元交互和自动补齐的组合只保留一次。"""
    values = [*VALUES[:2], dict(id="s", dimension="object_state", value="已打开", requires=["a"])]
    dimensions = Dimensions(values=values, interactions=[
        dict(value_ids=["s", "b", "a"], reason="读前状态与空输入联动"),
        dict(value_ids=["b", "s"], reason="边界依赖状态")])
    ranked = build_combinations(dimensions)
    assert ranked[0].value_ids == ["a", "b", "s"]
    assert sum(len(c.value_ids) == 3 for c in ranked) == 1
    assert all("a" in c.value_ids + c.prerequisite_ids for c in ranked if "s" in c.value_ids)


def test_three_way_state_keeps_setup_operation():
    """验证三元状态交互能同时传递必要的前序操作，且操作和样本准备分开。"""
    state = dict(id="s", dimension="object_state", value="流已打开", requires=["a"])
    dims = Dimensions(values=[*VALUES[:3], state], data_setup="准备文件",
                      interactions=[dict(value_ids=["s", "b", "c"], reason="打开状态影响边界读取")])
    plan = ScenarioPlan(dimensions=dims, combinations=build_combinations(dims))
    assert plan.combinations[0].prerequisite_ids == ["a"]
    plan.select(Proposals(scenarios=[proposal(1, "open(); write(''); read()")]))
    sent = plan.test_inputs()[1]
    assert sent["data_setup"] == "准备文件"
    assert sent["prerequisites"] == {"prior_operation": "open()"}
    assert set(sent["conditions"]) == {"input_boundary", "consumer", "object_state"}


def test_transitive_conflict_and_repeated_value():
    """验证间接前提产生的互斥也会剔除，且同义编号不会重复占用名额。"""
    dims = Dimensions(values=[
        dict(VALUES[0], excludes=["c"]), dict(VALUES[1], requires=["s"]), VALUES[2],
        dict(id="s", dimension="object_state", value="已打开", requires=["a"]),
        dict(VALUES[1], id="duplicate", requires=["s"])], interactions=[])
    ranked = build_combinations(dims)
    groups = [set(c.value_ids + c.prerequisite_ids) for c in ranked]
    assert {"a", "b", "s"} in groups
    assert all("duplicate" not in group and not {"b", "c"} <= group for group in groups)


@pytest.mark.parametrize("change", [
    dict(id="b"), dict(requires=["unknown"]), dict(excludes=["a"]),
    dict(requires=["b"], excludes=["b"]), dict(dimension="data_setup"),
])
def test_invalid_dimensions(change):
    """验证拒绝重复编号、无效依赖和把测试数据准备伪装成程序维度的回复。"""
    with pytest.raises(ValidationError):
        Dimensions(values=[dict(VALUES[0], **change), *VALUES[1:]], interactions=[])


def test_reject_dangling_or_same_axis_interactions():
    """验证交互只能引用存在且属于不同维度的取值。"""
    for refs in (["a", "x"], ["a", "a"], ["b", "e"]):
        with pytest.raises(ValidationError):
            Dimensions(values=[*VALUES, dict(VALUES[1], id="e", value="空白")],
                       interactions=[dict(value_ids=refs, reason="无效引用")])


def proposal(index, trigger):
    """构造带组合编号、数据准备和可观察调用的模型场景。"""
    return dict(combination_id=index, trigger=trigger, data_setup="", path="stream.py", line=1, rationale="检查读取")


def test_binding_expansion_limits():
    """验证十二个基础组合展开后可完整核查，最终仍只保留五个场景并送测三个。"""
    inputs = [dict(VALUES[1], id=f"x{i}", value=str(i)) for i in range(12)]
    dims = Dimensions(values=[VALUES[0], *inputs], interactions=[])
    plan = ScenarioPlan(dimensions=dims, combinations=build_combinations(dims))
    plan.enumerate_bindings()
    assert len(plan.combinations) == 24
    plan.select(Proposals(scenarios=[
        dict(proposal(i, f"call({i})"), argument_binding=c.argument_binding, argument_detail="参数 x",
             prior_object_state="已打开", result_dependency="state_only", dependency_detail="读原始输入")
        for i, c in enumerate(plan.combinations, 1)
    ]))
    assert len(plan.scenarios) == 5 and plan.selected_ids == [1, 2, 3]


def test_ambiguous_dependency_rejected():
    """验证编号重名时不能由纠错回复擅自决定原依赖的指向。"""
    values = [VALUES[0], dict(VALUES[1], requires=["a"]), dict(VALUES[2], id="a")]
    raw = json.dumps(dict(values=values, interactions=[]))
    corrected = Dimensions(values=[*values[:2], VALUES[2]], interactions=[])
    with pytest.raises(ValueError, match="重复编号"):
        check_dimension_correction(raw, corrected)


@pytest.mark.parametrize("fault", ["unknown", "duplicate", "absent", "conflict", "line", "binding"])
def test_path_validation(fault):
    """验证编号、依赖、跳过项、参数位置及引用范围异常都会被拒绝。"""
    item = dict(proposal(1, "read()"), result_dependency="state_only")
    skip = dict(combination_id=1, result_dependency="uses_result", reason="没有前序产物",
                kind="incompatible", evidence_lines=[])
    if fault == "unknown":
        skip["combination_id"] = 2
    elif fault == "conflict":
        skip["result_dependency"] = "state_only"
    elif fault == "line":
        skip["evidence_lines"] = [4]
    elif fault == "binding":
        item["argument_binding"] = "prior"
    skips = {"duplicate": [skip, skip], "absent": []}.get(fault, [skip])
    proposals = Proposals(scenarios=[item], skipped=skips)
    with pytest.raises(ValueError):
        proposals.check_paths({1: {"argument_binding": "none"}}, {1: ["uses_result", "state_only"]}, 3)


def test_dependency_eligibility():
    """验证前序位置或对象状态触发两种路径，单独的消费操作不强加前序状态。"""
    dims = Dimensions(values=[VALUES[1], VALUES[2], dict(VALUES[0], dimension="object_state")], interactions=[])
    plan = ScenarioPlan(dimensions=dims, combinations=build_combinations(dims))
    plan.enumerate_bindings()
    ids = [c.value_ids for c in plan.combinations]
    plan.enumerate_dependencies()
    assert ids == [c.value_ids for c in plan.combinations]
    for i, combo in enumerate(plan.combinations, 1):
        if "a" in combo.value_ids or combo.argument_binding == "prior":
            assert plan.dependency_checks[i] == ["uses_result", "state_only"]
        else:
            assert i not in plan.dependency_checks


def test_rank_and_limit():
    """验证乱序场景按组合重排并去重，越界不占名额，最终只发前三项生成测试。"""
    dimensions = Dimensions(values=VALUES, interactions=[], data_setup="准备两个样本")
    plan = ScenarioPlan(dimensions=dimensions, combinations=build_combinations(dimensions))
    plan.select(Proposals(scenarios=[
        proposal(7, "bad"), proposal(3, "call(1)"), proposal(2, "call(2)"),
        proposal(1, "call(1)"), proposal(1, "other"), proposal(3, "call(3)"),
        proposal(4, "call(4)"), proposal(5, "call(5)"), proposal(6, "call(6)")]))
    assert [s.combination_id for s in plan.scenarios] == [1, 2, 3, 4, 5]
    assert len(plan.rejected) == 4 and list(plan.test_inputs()) == [1, 2, 3]
    assert plan.test_inputs()[1]["data_setup"] == "准备两个样本"


def test_dependency_paths_share_combination():
    """验证同一状态下引用前序结果与独立消费两条路径均送测且保留依赖详情。"""
    dims = Dimensions(values=VALUES, interactions=INTERACTIONS)
    plan = ScenarioPlan(dimensions=dims, combinations=build_combinations(dims))
    scenarios = [
        dict(proposal(1, "read(alias)"), prior_object_state="已注册别名", result_dependency="uses_result",
             dependency_detail="读取别名指向的结果"),
        dict(proposal(1, "read(raw)"), prior_object_state="已注册别名", result_dependency="state_only",
             dependency_detail="直接读取原字段"),
        dict(proposal(1, "read(other)"), result_dependency="state_only"),
    ]
    plan.select(Proposals(scenarios=scenarios))
    sent = plan.test_inputs()
    assert sent[1]["result_dependency"] == "uses_result"
    assert sent[2]["dependency_detail"] == "直接读取原字段"
    assert len(plan.rejected) == 1
