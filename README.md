# PR Regression Agent

用可复跑的测试验证 Python PR 是否破坏了已有行为。输入一个 GitHub PR 链接，工具会固定改动前后的 Git 提交，让模型分析代码改动，并在两个独立的 Docker 容器中运行同一份 pytest 用例。只有**旧版通过、新版在指定断言失败或目标项目调用抛出经核实的 AttributeError**，报告才会标为「已复现」。

当前面向可公开读取的 GitHub PR，适合依赖能预装到同一测试镜像的 Python 项目。默认双阶段模式根据执行结果动态选择后续验证，通过场景枚举、测试变体生成和确定性语法修复扩大验证范围。

## 真实 PR 实测

在 Django、pytest、Flask、Click 和 Pydantic **5 个开源项目**中，用同一测试对比 PR 改动前后的行为。下表列出 **10 个复现了行为差异的 PR**，包括自主生成、关联探索和固定用例回放。每个 PR 只计一次。

| 上游 PR | 双版本观察 | 验证方式 |
| --- | --- | --- |
| [pytest #13966](https://github.com/pytest-dev/pytest/pull/13966) | 旧版允许间接参数化覆盖同名 fixture 的参数，新版报重复参数化错误 | 生成测试后在 Docker 中验证 |
| [Pydantic #6327](https://github.com/pydantic/pydantic/pull/6327) | 浮点数转 `Decimal` 时，新版结果出现额外小数位 | 生成测试后在 Docker 中验证 |
| [Django #19494](https://github.com/django/django/pull/19494) | 旧版聚合查询通过，新版在断言前抛出 `AttributeError` | 原测试不变，回放时根据 AST 和异常堆栈确认目标调用失败 |
| [Django #19072](https://github.com/django/django/pull/19072) | 修复测试后，两个用例均在旧版通过，新版预取查询分别缺少 `id` 和 `code` 列 | 固定用例反馈修复，1 条命中目标断言，1 条在查询时报错 |
| [Django #19246](https://github.com/django/django/pull/19246) | 排除外键 `backup` 后，新版校验约束时无法解析 `backup_id` | 从 diff 生成测试，旧版通过、新版目标断言失败 |
| [Django #16703](https://github.com/django/django/pull/16703) | 查询结果从字典多字段扩展到元组多一列，联合查询还触发了异常 | 从首轮结果自主探索 3 个变体 |
| [pytest #11780](https://github.com/pytest-dev/pytest/pull/11780) | 新版遗漏外层测试类初始化，并重复执行内层初始化 | 3 次独立运行均发现嵌套初始化异常，另用关联测试核对调用顺序 |
| [pytest #11041](https://github.com/pytest-dev/pytest/pull/11041) | 同一断言中新版重复调用 `next()`，提前耗尽迭代器 | 双版本执行并追踪调用次数 |
| [Flask #4682](https://github.com/pallets/flask/pull/4682) | 内层请求退出后，新版仍报告请求上下文存在 | 2 条初始测试和 3 条关联测试均复现上下文判断差异 |
| [Click #2991](https://github.com/pallets/click/pull/2991) | 退出隔离环境后，旧版可读标准错误流，新版读取已关闭的流时抛出 `ValueError` | 原测试复现差异，修复回放后命中目标断言 |

表中按实际执行观察统计。旧版通过、新版在目标操作上出现异常也计为行为差异。CLI 的「已复现」还要求满足[自动判定规则](#工作流程与判定)。案例涵盖不同实验设置，不能用这 10 个 PR 计算自主检出率。

### Click · 独立重复性实验

同一个 PR 从零审查三次，能否重复复现已知回归？在两个 Click 开发案例上，Agent 各有两次提出了相关候选，各有一次用生成的 pytest 复现了目标故障。

| 上游 PR 与目标故障 | 提出目标候选 | 新版执行到目标操作 | 双版本确认目标回归 |
| --- | ---: | ---: | ---: |
| [Click #2563](https://github.com/pallets/click/pull/2563) · 使用自定义 `Option` 子类时，`--help` 意外要求参数 | 2/3 | 1/3 | 1/3 |
| [Click #2934](https://github.com/pallets/click/pull/2934) · 普通命令逐行读完标准输入后异常退出 | 2/3 | 2/3 | 1/3 |

每次仅凭 diff 生成候选，再逐条生成测试。两次空白回复均计入分母。只有旧版通过、新版在指定断言失败且症状吻合才计入最后一列。逐轮报告、生成用例和命令输出保存在本地 `evaluation/click/`。

### pytest · 场景探索与自动修复实验

[pytest #11780](https://github.com/pytest-dev/pytest/pull/11780) 调整了 xUnit fixture 的注册方式。围绕该 PR 进行了场景探索、自动语法修复和关联场景验证实验。

| 实验 | 输入及设置 | 实测结果 |
| --- | --- | --- |
| 从零独立运行 | 仅输入 diff，Flash 开启思考，独立运行 3 次 | 5 条候选中有 4 条取得旧版通过、新版目标断言失败的证据，覆盖全部 3 轮。发现嵌套测试类初始化异常，预设静态方法回归命中 0/3 轮 |
| 语法自动修复回放 | 固定此前生成的 3 条存在内嵌脚本语法错误的用例 | 3/3 自动修复，零额外模型调用，1 条取得预设目标回归证据 |
| 关联场景探索 | 从一条已复现候选出发生成 3 个关联变体，再独立回放 | 3/3 旧版通过、新版目标断言失败，其中一条通过调用记录发现外层初始化遗漏、内层初始化重复 |

从零实验的总消耗为 228,754 Token。自动修复与关联场景实验使用历史候选或已生成用例，单独计算验证结果。

### Django · 从字典结果追踪到元组回归

[Django #16703](https://github.com/django/django/pull/16703) 调整了查询结果的列顺序。首轮仅凭 diff，Agent 发现 `values("num").alias(...)` 返回的字典多出了 `rank` 字段。以这条已复现的候选为起点，Agent 在没有额外提示目标路径的情况下，将 `values_list("num") → alias(rank=…) → list()` 列为第一个关联场景，并生成了可执行测试。

| 阶段 | 旧版通过、新版在指定断言失败 | 其中命中预设元组回归 |
| --- | --- | --- |
| 首轮纯 diff | 1/3 条用例，复现字典多字段 | 0/3 条 |
| 自主关联场景探索 | 枚举 5 个场景，自主选择 3 个生成测试，2/3 条满足判定 | 1/3 条 |

两版执行轨迹均确认先调用 `values_list()`，再调用 `alias()`，最后用 `list()` 求值。旧版返回 `[(42,)]`，新版 SQL 多选了 `1 AS "rank"`，返回 `[(42, 1)]`，第 12 行断言失败。另一个 `union()` 变体在求值时抛出 `FieldError`，未到达目标断言，计入行为差异，但不计入上表的断言命中数。

本次关联探索仅运行 1 轮，与首轮分开计分。实验直接调用项目的场景枚举和变体生成函数，使用开启思考的 DeepSeek Flash，在独立 Docker 容器中验证两版，未运行完整 CLI 流程。

上述 PR 均用于项目开发或调优，尚需在未参与调优的 PR 上评估检出率、误报率和关联探索的增量收益。原始报告与运行日志保存在本地实验目录。

## 跨仓库场景探索评测

在 6 个历史 PR 上完成 **45 轮对照实验**，匿名静态审核 **194 条生成测试**。每轮分别从原始 diff 生成直接候选和探索场景，生成阶段不提供历史答案。审核时对照上游工单和修复测试，只有完整覆盖触发条件且断言合理才记为命中。同一轮多条命中只计一次。

| 样本 | 普通场景 | 结构化场景 | 结构化场景＋风险排序 |
| --- | ---: | ---: | ---: |
| 首批 27 轮 · Django #17588、pytest #13966、Pydantic #6327 | 6/9 | 2/9 | 1/9 |
| 第二批 18 轮 · Django #18356、#16293、#15831 | 0/9 | 0/9 | 未纳入 |

- **增量发现**。首批直接候选命中 10/27 轮，场景探索命中 9/27 轮，两条路径重合 4 轮。场景探索额外命中 5 轮，合并后为 **15/27**。
- **成本与遗漏**。第二批结构化场景分支平均消耗 109,282 Token，约为普通场景的 2.40 倍。两组在截断前共生成 197 条有效提案，均未覆盖完整目标。例如 Django #16293 需要在查询条件右侧用 `F()` 引用前序聚合结果，仅在左侧使用聚合别名无法触发。
- **评分边界**。表中仅统计场景分支的静态命中。首批若排除 3 条有争议的等价路径，合并结果为 13/27。后续对 pytest #13966 和 Pydantic #6327 的 Docker 双版本验证单独列在上方，不回填静态评分。

## 快速开始

需要 Python 3.11+、Git、可运行 Linux 容器的 Docker，以及支持 Chat Completions JSON 输出的模型服务。以下命令以 PowerShell 为例，在项目根目录运行。

### 1. 安装 CLI 并构建测试镜像

```powershell
python -m pip install -e ".[test]"
docker build -t pr-regression-test -f docker/Dockerfile .
```

默认镜像包含 pytest 和教务 RAG 样例所需的依赖。审查其他仓库时，可预装目标项目的依赖，并通过 `--image` 指定镜像。只使用 `diff` 模式时可跳过镜像构建。[Dockerfile](docker/Dockerfile)

`single` 和 `dual` 在首次模型请求前，用所选镜像和正式 pytest 入口分别预检旧版与新版。每次审查额外启动两个断网容器，各限时 30 秒。预检不安装依赖，也不计入候选或业务测试。

- 检查仓库根目录 `pyproject.toml` 中静态声明的 `[project].dependencies`，在容器内按环境标记核对已安装发行包和版本。不会推断动态依赖、可选依赖或 `requirements.txt`。Python 版本不符合 `requires-python` 时在报告中警告。
- 对含 `django/__init__.py` 的 Django 源码仓库，另外检查 `asgiref`、`sqlparse`、`sqlite3` 和 `django` 能否导入，并核对 Django 来自挂载的源码。预检不替代用例自身的应用注册、建表和数据准备。
- 任一版本缺包、依赖版本不符或探针失败时，报告标为「待验证」，`reason` 说明原因，模型请求为零。请补齐镜像依赖或用 `--image` 指定兼容镜像。
- 报告的 `execution_context` 记录挂载位置、两版 Python 和 pytest 版本、依赖版本、仓库测试目录、相关模块搜索路径及诊断。生成用例时仅传递环境字段，不转发预检日志或诊断文本。`/tests/test_case.py` 是生成的用例，仓库自己的测试目录若存在则是 `/app/tests`。

### 2. 配置模型

直连官方 `deepseek-flash` 默认开启思考，单次输出上限为 393,216 Token，每个 PR 的默认总预算为 1,048,576 Token。所有阶段共用总预算，按实际用量计费。候选截断后尝试分块与汇总，全程沿用指定的思考模式。可通过环境变量降低额度。[DeepSeek 参数说明](https://api-docs.deepseek.com/api/create-chat-completion/)

其他模型的 `diff` 和 `dual` 候选阶段采用以下策略。

1. 使用完整 diff 和完整候选提示词，默认单次输出上限为 16,384 Token、每个 PR 总预算为 144,000 Token。候选回复截断时，在同一个 PR 内将默认额度分别提高到 32,768 和 288,000 Token，用完整 diff 重试一次。有效空列表结束候选分析，`dual` 继续独立枚举公开场景。格式错误或超时可按原设置重试一次。
2. 提额后仍截断时按文件或完整 hunk 分块，再用完整 diff 和分块候选汇总跨文件影响。汇总请求失败时，保留已通过校验的分块候选并去重。
3. 截断后无法分块，或分块与汇总未能交付候选且分析尚未完成时，若直连 DeepSeek 且本轮开启了思考，便用原完整 diff 和提示词关闭思考再请求一次。

分块与汇总使用扣除第三级和测试生成预留后的预算。`dual` 预留一条测试生成请求的估算额度。直连 DeepSeek 官方 API 默认开启思考模式，可设 `PR_DEEPSEEK_THINKING=disabled` 关闭。JSON 报告的 `requests` 记录阶段、触发原因、是否返回有效候选列表、实际思考设置、结束原因和 Token 用量。先在宿主环境配置 `DEEPSEEK_API_KEY`，然后在运行 CLI 的同一 PowerShell 会话执行以下命令。

```powershell
$env:PR_MODEL_URL = 'https://api.deepseek.com/chat/completions'
$env:PR_MODEL_NAME = 'deepseek-flash'
$env:PR_DEEPSEEK_THINKING = 'enabled'
$env:PR_MAX_OUTPUT_TOKENS = '393216'
$env:PR_TOKEN_BUDGET = '1048576'
$env:PR_MODEL_KEY = $env:DEEPSEEK_API_KEY
```

| 环境变量 | 用途 |
| --- | --- |
| `PR_MODEL_URL` | 完整的 HTTPS Chat Completions 地址，包含接口路径 |
| `PR_MODEL_NAME` | 模型名称 |
| `PR_MODEL_KEY` | 模型服务的 Bearer 凭证，按服务要求配置 |
| `PR_DEEPSEEK_THINKING` | 直连 DeepSeek 时的思考模式，默认 `enabled`，可显式设为 `disabled` |
| `PR_TOKEN_BUDGET` | 单个 PR 的输入与输出总预算，官方 Flash 默认 `1048576`，其他模型默认 `144000`。非 Flash 的默认额度遇候选截断时可提高到 `288000` |
| `PR_MAX_OUTPUT_TOKENS` | 单次请求的输出上限，官方 Flash 默认 `393216`，其他模型默认 `16384`。非 Flash 的默认上限遇候选截断时可提高到 `32768`，实际请求受剩余总预算约束 |

模型服务需返回 JSON 对象，并提供 `usage.prompt_tokens` 和 `usage.completion_tokens`。默认审查流程中的目标项目源码上下文来自 PR diff，探索阶段追加生成的测试代码和既有执行结果。模型调用按服务商规则计费。

### 3. 审查一个 PR

下面用教务 RAG 的全角数字归一化回归样例演示。

```powershell
pr-regression-agent https://github.com/liujiawei2006/academic-affairs-qa/pull/1 --output report.json
```

| 模式 | 模型能看到什么 | 输出 |
| --- | --- | --- |
| `diff` | PR diff | 回归候选，有候选时标为「待验证」 |
| `single` | PR diff 和执行环境 | 同一会话定位候选、生成测试，随后由 Docker 验证 |
| `dual`（默认） | 候选阶段只使用 PR diff。生成初始测试、补充测试和变体时加入执行环境。定向及关联探索使用原用例和两版结果 | 逐条生成测试并验证，根据执行反馈追加场景探索 |

默认由模型从最多 5 个场景中选择最多 3 个生成测试。单次审查和批量评测均可添加 `--structured-scenarios`，仅在 `dual` 中启用结构化组合。固定快照脚本可传入 `Report(..., structured_scenarios=True)`。

开启后，空候选补充、双通过重试及已开启的关联探索先提取维度，由程序生成并排序最多 12 组基础条件，再按参数位置展开为最多 24 个核查编号。模型核查后按组合顺序保留最多 5 个场景，取前 3 个生成测试。每轮探索正常使用最多 3 次模型请求，共享 PR 预算。报告的 `structured_scenarios` 记录开关，实际触发后可在顶层或来源候选的 `scenario_plan` 查看组合与入选编号。

当组合及其前提中同时存在输入边界和前序操作、对象状态或消费操作之一，程序依次枚举 `argument_binding=consumer`（后续消费）和 `prior`（形成状态的前序操作），其余组合用 `none`。例如先构造 `e = Expr(x)` 再调用 `finish(e)`，输入 x 归后续消费。若 `prepare(e)` 形成状态后再执行 `finish(y)`，x 归前序操作。模型跳过不合法的位置，并在 `argument_detail` 写明操作与参数路径。程序拒绝位置标签不符、指定位置缺少说明或前序位置缺少状态的场景。该步骤独立于测试执行后的 `--enumerate-parameter-positions`。

对照实验可在单次审查或批量评测中添加 `--risk-ranked-scenarios`。开关默认关闭，开启时自动启用 `dual` 的结构化组合，追加一次模型请求，从 diff 评估行为变化、修改意图、间接影响、兼容性和可见测试覆盖。候选先经 30 次本地覆盖搜索（K），再结合五维风险重排（L），继续使用既有场景核查和选用流程。固定快照可传入 `Report(..., risk_ranked_scenarios=True)`。报告通过 `risk_ranked_scenarios` 记录开关，`scenario_plan` 保存原始评分、覆盖搜索顺序和重排结果。开启后每轮场景探索最多 4 次模型请求，共用 PR 预算。

单次审查和批量评测可加 `--check-trigger`，仅在 `dual` 生效。每个已执行用例用最终源码、候选触发条件及预检环境独立请求一次模型核查。报告中 `trigger_check` 记录判断与理由。条件不符或证据不足时保留原始执行结果，标为待验证，跳过该用例的双通过和关联探索。这个检查依据代码与环境，无法证明运行时分支实际命中。

模型回复校验失败时，`requests[]` 中的 `invalid_reply` 和 `validation_issues` 保留回复正文及字段路径、错误类型和原因。场景请求遇到有正文的 JSON 或结构校验错误时，在保留后续预算的前提下额外纠错一次，`correction_of` 指向原请求序号（从 1 开始）。截断、空正文和预算不足时跳过纠错。各阶段正常请求数另计。

风险评分要求每个输入编号恰好出现一次，`coverage` 的键与 `consumers` 完全相同，后者为空时填 `{}`。这些编号错误也可纠错一次。维度纠错会比对可恢复的原始取值、依赖、互斥和交互端点，允许删除未知引用、自引用和非法交互，或把非法交互缩为合法子集。无法核对原取值、改写有效条件或擅自替换端点时停止本轮探索并保留两次诊断。

在默认双阶段模式基础上，可选择对已复现的候选追加一轮关联场景探索。

```powershell
pr-regression-agent https://github.com/liujiawei2006/academic-affairs-qa/pull/1 --mode dual --explore-related --output report.json
```

`--image` 默认使用 `pr-regression-test`，`--output` 默认写入 `report.json`。用 `pr-regression-agent --help` 查看参数。退出码 `0` 表示报告已写入，审查结论见报告的 `status`，流程错误见 `reason`。

## 工作流程与判定

```mermaid
flowchart TD
    PR["GitHub PR"] --> S["固定旧版与新版 SHA"]
    S -->|diff| A["模型分析 diff，定位候选"]
    S -->|single / dual| ENV["双版本 Docker 环境预检"]
    ENV -->|通过| A
    ENV -->|失败，零模型请求| R
    A -->|diff| R["结构化 JSON 报告"]
    A -->|single / dual 有候选| B["生成 pytest 用例"]
    A -->|dual 零候选| O["仅用完整 diff 枚举最多 5 个公开场景"]
    O -->|无场景| R
    O -->|有场景| K
    B --> C["语法预检与有限自动修复"]
    C -->|通过| D["首次 Docker 双版本验证"]
    C -->|无法通过预检| R
    D --> E{"结果判定"}
    E -->|两版通过| F{"dual 模式？"}
    E -->|已复现| G{"dual 且开启关联探索？"}
    E -->|待验证| P{"已开启 --repair-tests 且有受支持的修复并通过模型审核？"}
    P -->|否| R
    P -->|是| Q["预检并重新双版本验证一次"]
    Q --> R
    F -->|否| R
    F -->|是| H["探索遗漏的触发条件"]
    G -->|否| R
    G -->|是| I["保存首个直接复现候选，常规验证后再探索"]
    H --> J["枚举最多 5 个公开使用场景"]
    I --> J
    J -->|无场景| R
    J -->|有场景| K["批量生成最多 3 条测试变体"]
    K --> L["场景编号校验与 AST 去重"]
    L -->|存在有效变体| M["语法预检与有限自动修复"]
    L -->|无有效变体| R
    M -->|通过| N["逐条 Docker 双版本验证"]
    M -->|无法通过预检| R
    N -->|待验证| P
    N -->|其他结果| R
```

1. **固定提交。** 从 GitHub API 获取 base 和 head。旧版取二者的共同祖先，新版取 PR head。获取 Git 对象时再次校验 head，变化时将原因写入报告。
2. **生成测试。** 模型根据 diff 给出候选的文件位置、触发条件和预期行为。默认流程为每条候选单独生成 pytest 用例。
3. **预检测试。** 通过 Python AST 检查外层测试，并静态解析能够确定内容的内嵌 Python 脚本。对可唯一定位的换行符转义错误进行确定性修复，全部复检通过后使用修复源码。无法静态展开的脚本交给隔离执行验证。
4. **验证行为。** 两个容器使用同一镜像和同一份用例，分别挂载对应版本的源码。容器断网运行，源码和测试只读挂载，每版限时 30 秒。结合 pytest 执行阶段、异常类型与断言位置判定结果。
5. **根据反馈继续探索。** 双通过的候选尝试寻找不同触发条件，开启关联探索时从已复现候选扩展其他场景。两种分支共享场景枚举、变体生成、预检与执行机制。
6. **保存证据。** JSON 记录 `before_sha`、`after_sha`、候选位置、用例源码、pytest 节点 ID、目标断言行、两版运行结果、耗时和 Token 用量。每条测试的 `validation` 保存语法预检、修复前源码、修复记录和实际执行源码。

执行反馈修复默认关闭，仅在 `dual` 模式加 `--repair-tests` 时启用。报告的 `repair_tests` 记录开关。初始候选、双通过后的变体和关联探索变体各自最多追加一次模型审核和一组双版本验证，共用 PR 预算。**已有镜像需按上面的构建命令重新构建**，旧探针缺少调用范围时跳过新的赋值修复。仅在 setup 和 teardown 正常、调用失败位置明确且只有一条目标断言时，才考虑以下修改。

可在单次审查或批量评测中添加 `--check-old-expectation`，让模型在执行前独立推导旧版预期，报告保存为 `expectation_prediction`。同时开启 `--repair-tests` 时，两版均在同一目标断言失败且有旧版断言反馈，才请求模型审核。审核材料仅含旧版反馈。批准后可替换目标等式右侧的整数预期值并双版重跑一次。报告通过 `expectation_audit` 和 `initial_attempt` 保留审核及原始证据。固定快照脚本可使用 `Report(..., check_old_expectation=True)`。

旧版预期推导可按需读取固定旧版快照中的 Python 文件，最多两段，每段最多 100 行、12,000 字符。报告 `requests` 中的 `old_expectation` 记录每次推导请求，`old_source` 和 `old_source_status` 记录请求位置及是否提供片段。每条用例的推导会话共用 `PR_OLD_EXPECTATION_OUTPUT_TOKENS` 指定的输出额度（默认 16,384，正整数）。可选的 `old_expectation_audit` 反馈审核另用一次同等上限，关闭读取。两者同时受全局单次上限和 PR 剩余额度约束。

结构化场景用 `result_dependency` 标记后续操作是否引用前序产物（`uses_result`）、只依赖已形成的状态（`state_only`）或没有前序依赖（`none`）。前两类需填写 `prior_object_state` 和 `dependency_detail`，同一组合可以保留不同依赖方式的调用，按原名额选送测试。

前后操作可以分别构造独立表达式，边界只约束指定的业务位置。若组合或其前提包含前序操作、对象状态，或参数位置为 `prior`，程序在 `scenario_plan.dependency_checks` 中为原编号列出 `uses_result` 和 `state_only` 两条待核查路径。每条都须给出场景或跳过理由。其他组合至少须回复一次。程序仍按组合编号排序，最多保留 5 个场景、选送 3 个测试。

`scenario_plan.skipped` 记录组合编号、依赖方式、跳过类别、理由和 `evidence_lines`。证据为本次请求中 diff 文本的行号，从 1 开始计入文件头和空行，最多 8 个，无直接依据时用空列表。程序检查行号范围，证据能否支持结论仍需核对。缺项、重复路径、错绑和越界引用进入已有的一次格式纠错。正常跳过不触发额外复核。

单次审查和批量评测支持默认关闭的 `--enumerate-parameter-positions`，固定快照可使用 `Report(..., enumerate_parameter_positions=True)`。常规 `dual` 审查结束后，针对含唯一显式 `filter=Q()` 的已执行用例，模型审核同一测试中的其他赋值调用是否支持该过滤参数。每个原用例最多验证三处。程序按审核结果移动参数并用 AST 校验保留数据、调用顺序和断言，然后通过现有执行器验证双版本。报告的 `parameter_position_trials` 保存原用例、搬移变体、模型错误和双版本证据。批量汇总单列变体数和双版本确认数。

- 两版在同一行拒绝同一个关键字时，允许移除候选描述未指定的多余常量参数。
- 旧版通过、新版在给断言提供结果的查询赋值处报 SQLite 缺列时，要求原候选已指出该列。仅将同一位置、同一异常类型和完全相同的缺列消息纳入目标断言。查询成功仍执行完整原判断，其他错误继续抛出。
- 旧版通过、新版在目标断言求值时抛出异常时，仅处理测试函数直属的单行 `assert 调用(...) == 常量`。候选的 `suspected` 须事先在同一句中指出调用及“异常类型: 消息”。支持内置 ValueError、TypeError、RuntimeError、IndexError、KeyError 和 AttributeError。探针用消息摘要核对预测，允许预测省略末尾英文句号。重跑时调用一次，成功则按原值比较，仅当异常类型和完整消息与首轮一致时才使目标断言失败，其他异常继续抛出。

- 对仍待验证的用例，旧版通过、新版在函数末尾的 `result = call(...)` 抛出上述六类内置异常时，要求下一句直接比较 `assert result == expected`（也允许其他单次比较）。探针用指令范围匹配最外层调用，入口和抛错点均须位于项目内。仅当模型认可公开 API 用法、预期依据、异常归属、与 diff 的关联及契约保留五项时才重跑。无需预先预测完整消息，重跑时核对异常类型、消息摘要、入口及最终抛错位置，正常返回仍执行原比较。

本地构造 `proposed_test`，模型只能审核。报告用 `repair_decision` 记录决定和原因，审核请求失败写入 `retry_error`。重跑后，原始用例及两版日志在 `initial_attempt`，修复用例及两版日志在当前条目，日志字段为 `execution_logs`。双通过分支顶层的 `initial_attempt` 始终指向初始候选，查看变体修复前的证据请用 `variant_attempts[i].initial_attempt`。修复结果不再触发修复或探索。`confirmation_counts` 按用例分别统计首次执行直接确认和执行反馈修复后确认，提升到顶层的变体只计一次。

`dual` 模式得到有效空候选列表时，默认仅用完整 diff 独立枚举最多五个公开使用场景。枚举时无需预判新版失败。有场景时再请求一次，批量生成最多三条测试及各自的旧版预期和新版风险。两次请求共用原 PR 预算，阶段分别为 `public_scenarios` 和 `scenario_tests`。报告的 `public_scenarios.scenarios` 保留调用和理由，`candidates` 中的 `public_scenario_id` 从 1 开始对应场景。补充用例沿用编号校验、去重、双版本验证和可选修复，不再触发探索。此分支无需开启 `--explore-related`。

`dual` 模式有初始候选时，默认只对首次两版均通过的候选追加探索。第一次请求结合原调用、两版结果和 diff 枚举最多五种公开使用场景，第二次请求从中选取最多三个，批量生成独立的 pytest 用例。场景为空时跳过第二次请求。执行前检查场景编号、空用例并进行基础 AST 去重。各变体分别执行双版本验证，结果不再触发探索。

双通过探索和关联探索共用变体格式。每条变体在同一次生成请求中返回 `scenario_id`、`expected`、`suspected` 和 `test`。`expected` 描述当前输入下旧版应有的结果，需与目标断言一致。`suspected` 描述当前场景下新版可能出现的行为偏差。修复资格判断、模型审核和报告均使用该变体执行前的预测。任一预测缺失或仅含空白时，整批回复校验失败，保留初始候选并记录 `retry_error`。旧格式变体生成回复不能直接用于新格式回放。

可在 `dual` 命令后加 `--explore-related` 开启关联探索。每个 PR 按候选顺序选择首个原始用例直接确认复现的候选，等常规验证完成后再使用剩余预算，默认最多追加两次探索请求，开启结构化组合后最多三次，两种策略均最多追加三组双版本验证。报告的 `explore_related` 记录开关，来源候选保留原用例和判定，关联场景及验证结果分别写入该候选的 `exploration` 和 `variant_attempts`。即使追加请求失败，原始复现证据仍保留，错误记入 `retry_error`。

对于首次双通过的候选，报告中的 `exploration` 保存原调用分析和场景，`variant_attempts` 保存逐条验证结果。顶层优先展示已复现的变体，其次为待验证，最后为两版通过。`initial_attempt` 保留首次证据，`refinement` 记录选中条件和测试。没有可执行变体时保留原结果，模型错误、编号错误和重复用例记入 `retry_error`。

| 结论 | 判定条件 |
| --- | --- |
| 已复现 | 至少一个候选的用例在旧版通过，新版在指定断言处触发 `AssertionError`，或目标项目调用抛出符合下述条件的 `AttributeError` |
| 待验证 | 尚未复现，且存在无法确认的候选或流程错误，例如缺少依赖、超时、用例未收集或无法确认目标断言 |
| 本次未发现 | 审查未提出候选，或所有候选用例在两版均通过 |

默认直接确认的 `target_call_failed` 无需开启修复。旧版须通过，新版在测试函数末尾的 `result = call(...)` 抛出内置 `AttributeError`，下一句目标断言须直接比较该变量（允许断言消息）。要求调用范围与名称匹配、入口和抛错点均在项目内，且 setup 和 teardown 正常。该结果与目标断言失败分别记录。

### 调用链源码检索（已关闭）

单次审查和批量评测均已关闭源码检索。旧命令的 `--retrieve-callers` 和旧实验脚本传入的 `retrieve_callers=True` 会被忽略并提示。场景枚举不再额外读取源码，双版本执行、场景探索和修复开关不受影响。新报告记录 `retrieve_callers: false` 和 `caller_retrieval: null`。

历史报告的 `caller_retrieval` 字段仍可按下表核查。

| 字段 | 含义 |
| --- | --- |
| `symbols`、`lines_read`、`snippets`、`duration_ms` | 检索符号、各文件读取行数、带位置和方向的片段、一次本地检索的耗时 |
| `uses[]` | 每次枚举的分支、候选序号、请求序号、实际提供的片段编号和跳过原因，序号从 1 开始 |
| `added_input_bytes`、`request_input_tokens`、`request_output_tokens` | 相对原枚举新增的 UTF-8 输入字节数，以及整次枚举的实测 Token。后两项已计入 PR 总用量，服务端未单独计量片段 Token |
| `scenario_basis` | 模型为各场景给出的组合条件、理由与片段引用。引用只表示模型自述，不能单独证明检索带来增益 |
| `selected_ids`、`paired_result_ids`、`confirmed_ids` | 通过筛选、获得两版运行结果、严格确认的场景编号。获得两版结果也可能是准备失败，仍需核对目标调用 |

## 对照评估

以下三种模式的对照使用教务 RAG 项目的人工构造 PR，与上方真实 PR 实验分开统计。

评估脚本对每个 PR 获取一次源码快照，让三种模式使用同一对 SHA、模型和预算。样例和人工标签保存在 [evaluation/cases.json](evaluation/cases.json)。

```powershell
python evaluation/run.py --cases evaluation/cases.json
```

结果写入 `evaluation/results/batch-*`，包含本轮标签副本、每个 PR 和模式的原始报告（例如 `001-single.json`），以及 `summary.json`。可用 `--output` 指定结果父目录、用 `--image` 指定测试镜像。

汇总只纳入 URL 和两个 SHA 都匹配的报告。回归候选按文件、触发条件和预期行为匹配人工标签，同一行为在同个 PR、同种模式下最多计一次检出和复现。可用原始报告核对关键词匹配结果。人工标为待验证的样例单独统计。`failed_runs` 记录 SHA 匹配的流程失败，`excluded` 记录被排除的报告，`unverified_reports` 统计结论为「待验证」的报告。

### DeepSeek 实测（2026-11-24）

以下为调整默认流程前的历史数据。使用 DeepSeek 官方 `deepseek-flash` 非思考模式。每种模式覆盖相同的三个教务 RAG 草稿 PR，每个 PR × 模式预算为 64,000 Token。双 Agent 交接修正后三个 `dual` 样例重新运行，`diff` 和 `single` 沿用相同模型配置的先前报告。

| 样例 | 人工标签 |
| --- | --- |
| [PR #1 · 全角数字归一化](https://github.com/liujiawei2006/academic-affairs-qa/pull/1) | 回归。新版保留全角数字，影响数值归一化 |
| [PR #2 · 简化空白清理](https://github.com/liujiawei2006/academic-affairs-qa/pull/2) | 正常改动。两版均通过预先编写的行为断言 |
| [PR #3 · Unicode 归一化依赖](https://github.com/liujiawei2006/academic-affairs-qa/pull/3) | 待验证。镜像缺少 `unicodedata2` |

| 模式 | 检出 | 误报 | 复现 | 待验证报告 | 耗时（秒） | 输入 / 输出 Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `diff` | 1 | 0 | 0 | 2 | 4.79 | 1,782 / 262 |
| `single` | 1 | 0 | 1 | 1 | 17.14 | 18,212 / 564 |
| `dual` | 1 | 0 | 0 | 1 | 5.86 | 7,029 / 277 |

三种模式都找到了 PR #1 的回归。`single` 生成的用例在旧版通过、新版在目标断言失败。`dual` 的用例标错断言行号，在执行前被记为「待验证」。表中耗时为各模式在三个 PR 上的合计，排除共用的源码拉取时间。

## 项目结构与测试

| 路径 | 职责 |
| --- | --- |
| [src/pr_regression/source.py](src/pr_regression/source.py) | 获取 GitHub PR 元数据，固定快照和 diff，按需读取源码 |
| [src/pr_regression/agents.py](src/pr_regression/agents.py) | 模型适配、候选分析、场景枚举、变体生成和 Token 计量 |
| [src/pr_regression/dimensions.py](src/pr_regression/dimensions.py) | 结构化场景的维度约束、组合排序和场景筛选 |
| [src/pr_regression/callers.py](src/pr_regression/callers.py) | 有限调用点检索、条件分支片段和场景引用记录 |
| [src/pr_regression/validation.py](src/pr_regression/validation.py) | Python 语法预检、有限确定性修复及审计记录 |
| [src/pr_regression/runner.py](src/pr_regression/runner.py)、[docker/](docker/) | 容器执行与 pytest 结果采集 |
| [src/pr_regression/judge.py](src/pr_regression/judge.py)、[report.py](src/pr_regression/report.py) | 判定回归，保存首轮、变体、修复和模型用量证据 |
| [src/pr_regression/cli.py](src/pr_regression/cli.py) | CLI 参数、双版本结果分支调度、变体去重和终端摘要 |
| [evaluation/](evaluation/)、[tests/](tests/) | 对照评估、单元测试与集成测试 |

启动 Docker 并构建默认测试镜像后运行以下命令。测试使用预设的 GitHub API 和模型回复，可以离线验证 Git 快照、容器执行与报告汇总。

```powershell
python -m pytest -q
```

样例代码位于 [examples/empty_retrieval/](examples/empty_retrieval/) 和 [examples/academic_affairs_qa/](examples/academic_affairs_qa/)。项目的五项实施计划保存在 [历史版 README](https://github.com/liujiawei2006/pr-regression-agent/blob/af33ff36b62c7fffc44fa669faa94ddde92f22ef/README.md)。
