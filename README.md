# PR Regression Agent

用可复跑的测试验证 Python PR 是否破坏了已有行为。输入一个 GitHub PR 链接，工具会固定改动前后的 Git 提交，让模型分析代码改动，并在两个独立的 Docker 容器中运行同一份 pytest 用例。只有**旧版通过、新版在指定断言失败**，报告才会标为「已复现」。

当前面向可公开读取的 GitHub PR，适合依赖能预装到同一测试镜像的 Python 项目。

## 快速开始

需要 Python 3.11+、Git、可运行 Linux 容器的 Docker，以及支持 Chat Completions JSON 输出的模型服务。以下命令以 PowerShell 为例，在项目根目录运行。

### 1. 安装 CLI 并构建测试镜像

```powershell
python -m pip install -e ".[test]"
docker build -t pr-regression-test -f docker/Dockerfile .
```

默认镜像包含 pytest 和教务 RAG 样例所需的依赖。审查其他仓库时，可预装目标项目的依赖，并通过 `--image` 指定镜像。只使用 `diff` 模式时可跳过镜像构建。[Dockerfile](docker/Dockerfile)

### 2. 配置模型

直连官方 `deepseek-flash` 默认开启思考，单次输出上限为 393,216 Token，每个 PR 的默认总预算为 1,048,576 Token。所有阶段共用总预算，按实际用量计费。候选截断后尝试分块与汇总，全程沿用指定的思考模式。可通过环境变量降低额度。[DeepSeek 参数说明](https://api-docs.deepseek.com/api/create-chat-completion/)

其他模型的 `diff` 和 `dual` 候选阶段采用以下策略。

1. 使用完整 diff 和完整候选提示词，默认单次输出上限为 16,384 Token、每个 PR 总预算为 144,000 Token。候选回复截断时，在同一个 PR 内将默认额度分别提高到 32,768 和 288,000 Token，用完整 diff 重试一次。有效空列表直接结束，格式错误或超时可按原设置重试一次。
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
| `PR_TOKEN_BUDGET` | 单个 PR 的输入与输出总预算，官方 Flash 默认 `1048576`，其他模型默认 `144000`。候选截断时可提高到 `288000`，已用 Token 继续计入。自定义额度保留 |
| `PR_MAX_OUTPUT_TOKENS` | 单次请求的输出上限，官方 Flash 默认 `393216`，其他模型默认 `16384`。候选截断时可提高到 `32768`。自定义额度保留 |

模型服务需返回 JSON 对象，并提供 `usage.prompt_tokens` 和 `usage.completion_tokens`。审查请求的代码输入只有 PR diff。模型调用按服务商规则计费。

### 3. 审查一个 PR

下面用教务 RAG 的全角数字归一化回归样例演示。

```powershell
pr-regression-agent https://github.com/liujiawei2006/academic-affairs-qa/pull/1 --output report.json
```

| 模式 | 模型能看到什么 | 输出 |
| --- | --- | --- |
| `diff` | PR diff | 回归候选，有候选时标为「待验证」 |
| `single` | PR diff | 同一会话定位候选、生成测试，随后由 Docker 验证 |
| `dual`（默认） | 候选阶段使用 PR diff，测试阶段使用同一 diff 和当前候选 | 先定位候选，再为每条候选开启独立会话编写测试，随后由 Docker 验证 |

`--image` 默认使用 `pr-regression-test`，`--output` 默认写入 `report.json`。用 `pr-regression-agent --help` 查看参数。退出码 `0` 表示报告已写入，审查结论见报告的 `status`，流程错误见 `reason`。

## 工作流程与判定

```mermaid
flowchart LR
    PR["GitHub PR"] --> S["固定旧版与新版 SHA"]
    S --> A["模型审查 diff"]
    S --> V["Docker 双版本执行"]
    A -->|single / dual 生成 pytest| V
    A -->|diff 输出候选| R["终端摘要与 JSON 报告"]
    V --> J["核对 pytest 结果与目标断言"]
    J --> R
```

1. **固定提交。** 从 GitHub API 获取 base 和 head。旧版取二者的共同祖先，新版取 PR head。获取 Git 对象时再次校验 head，变化时将原因写入报告。
2. **生成测试。** 模型根据 diff 给出候选的文件位置、触发条件和预期行为。默认流程为每条候选单独生成 pytest 用例。
3. **验证行为。** 两个容器使用同一镜像和同一份用例，分别挂载对应版本的源码。容器断网运行，源码和测试只读挂载，每版限时 30 秒。
4. **保存证据。** JSON 记录 `before_sha`、`after_sha`、候选位置、用例源码、pytest 节点 ID、目标断言行、两版运行结果、耗时和 Token 用量。

`dual` 模式默认只对首次两版均通过的候选追加探索。第一次请求结合原调用、两版结果和 diff 枚举最多五种公开使用场景，第二次请求从中选取最多三个，批量生成独立的 pytest 用例。场景为空时跳过第二次请求。各变体在两版分别执行一次，结果不再触发探索。

可在 `dual` 命令后加 `--explore-related` 开启关联探索。每个 PR 按候选顺序选择首个原始用例旧版通过、新版目标断言失败的候选，等常规验证完成后再使用剩余预算，最多追加两次模型请求和三组双版本验证。报告的 `explore_related` 记录开关，来源候选保留原用例和判定，关联场景及验证结果分别写入该候选的 `exploration` 和 `variant_attempts`。即使追加请求失败，原始复现证据仍保留，错误记入 `retry_error`。

对于首次双通过的候选，报告中的 `exploration` 保存原调用分析和场景，`variant_attempts` 保存逐条验证结果。顶层优先展示已复现的变体，其次为待验证，最后为两版通过。`initial_attempt` 保留首次证据，`refinement` 记录选中条件和测试。没有可执行变体时保留原结果，模型错误、编号错误和重复用例记入 `retry_error`。

| 结论 | 判定条件 |
| --- | --- |
| 已复现 | 至少一个候选的用例在旧版通过，并在新版触发指定文件和行号上的 `AssertionError` |
| 待验证 | 尚未复现，且存在无法确认的候选或流程错误，例如缺少依赖、超时、用例未收集或无法确认目标断言 |
| 本次未发现 | 审查未提出候选，或所有候选用例在两版均通过 |

## 对照评估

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
| [src/pr_regression/agents.py](src/pr_regression/agents.py) | 模型适配、三种审查模式和 Token 计量 |
| [src/pr_regression/runner.py](src/pr_regression/runner.py)、[docker/](docker/) | 容器执行与 pytest 结果采集 |
| [src/pr_regression/judge.py](src/pr_regression/judge.py)、[report.py](src/pr_regression/report.py) | 判定回归并保存结构化证据 |
| [src/pr_regression/cli.py](src/pr_regression/cli.py) | CLI 参数、流程调度和终端摘要 |
| [evaluation/](evaluation/)、[tests/](tests/) | 对照评估、单元测试与集成测试 |

启动 Docker 并构建默认测试镜像后运行以下命令。测试使用预设的 GitHub API 和模型回复，可以离线验证 Git 快照、容器执行与报告汇总。

```powershell
python -m pytest -q
```

样例代码位于 [examples/empty_retrieval/](examples/empty_retrieval/) 和 [examples/academic_affairs_qa/](examples/academic_affairs_qa/)。项目的五项实施计划保存在 [历史版 README](https://github.com/liujiawei2006/pr-regression-agent/blob/af33ff36b62c7fffc44fa669faa94ddde92f22ef/README.md)。
