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

直连 DeepSeek 官方 API 时默认开启思考模式，重试沿用当前设置。可将 `PR_DEEPSEEK_THINKING` 设为 `disabled` 做关闭思考的对照。JSON 报告的 `requests` 按发送顺序记录模型名、实际思考设置、输出上限、结束原因及用量。先在宿主环境配置 `DEEPSEEK_API_KEY`，然后在运行 CLI 的同一 PowerShell 会话执行以下命令。

```powershell
$env:PR_MODEL_URL = 'https://api.deepseek.com/chat/completions'
$env:PR_MODEL_NAME = 'deepseek-flash'
$env:PR_MODEL_KEY = $env:DEEPSEEK_API_KEY
```

| 环境变量 | 用途 |
| --- | --- |
| `PR_MODEL_URL` | 完整的 HTTPS Chat Completions 地址，包含接口路径 |
| `PR_MODEL_NAME` | 模型名称 |
| `PR_MODEL_KEY` | 模型服务的 Bearer 凭证，按服务要求配置 |
| `PR_TOKEN_BUDGET` | 单个 PR 在单种模式下的输入与输出总预算，默认 `64000`。双 Agent 的两个会话共享这份预算 |
| `PR_MAX_OUTPUT_TOKENS` | 单次请求的输出上限，默认 `4096`。总预算不足时自动缩小。 |

模型服务需返回 JSON 对象，并提供 `usage.prompt_tokens` 和 `usage.completion_tokens`。请求包含 PR diff，工具模式还会按需发送从固定快照读取的源码。模型调用按服务商规则计费。

### 3. 审查一个 PR

下面用教务 RAG 的全角数字归一化回归样例演示。

```powershell
pr-regression-agent https://github.com/liujiawei2006/academic-affairs-qa/pull/1 --mode single --output report.json
```

| 模式 | 模型能看到什么 | 输出 |
| --- | --- | --- |
| `diff` | PR diff | 回归候选，有候选时标为「待验证」 |
| `single`（默认） | PR diff 和按需读取的快照文件 | 同一会话定位候选、生成测试，随后由 Docker 验证 |
| `dual` | PR diff 和按需读取的快照文件 | 审查会话定位候选，验证会话逐条编写测试，随后由 Docker 验证 |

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
2. **生成测试。** 模型给出候选的文件位置、触发条件和预期行为。工具模式可读取固定快照内的文件，并为每条候选生成一个 pytest 用例。
3. **验证行为。** 两个容器使用同一镜像和同一份用例，分别挂载对应版本的源码。容器断网运行，源码和测试只读挂载，每版限时 30 秒。
4. **保存证据。** JSON 记录 `before_sha`、`after_sha`、候选位置、用例源码、pytest 节点 ID、目标断言行、两版运行结果、耗时和 Token 用量。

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

使用 DeepSeek 官方 `deepseek-flash` 非思考模式。每种模式覆盖相同的三个教务 RAG 草稿 PR，每个 PR × 模式预算为 64,000 Token。双 Agent 交接修正后三个 `dual` 样例重新运行，`diff` 和 `single` 沿用相同模型配置的先前报告。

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
