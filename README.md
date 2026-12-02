# CodeLens V6 — Evidence-Grounded Repository Issue Localization Agent

CodeLens V6 是一个面向真实开源代码库的**多步缺陷定位与可验证证据溯源 Agent 系统**。系统基于 `StateGraph`（原生兼容 `LangGraph` 并内置零依赖流式执行引擎），结合 **AST 符号大纲导航、Okapi BM25 源码加权检索、长上下文自动折叠（Context Folding）与双重契约有界自愈（Bounded Grounding Repair）**，确保最终输出的每一处代码行号引用均经过工具真实读取与文件级 `SHA-256` 完整性核验（**100% 零幻觉引用**）。

---

## 一、系统架构与核心机制

```mermaid
flowchart LR
    A["Issue / Stacktrace 原文"] --> B["结构化信号预提取<br/>(多层异常栈帧 / 反引号标识符 / BM25 候选)"]
    B --> C["decide 节点<br/>(LLM Thinking 多步推理 / BM25 规划)"]
    C -->|"pending_calls"| D["tools 节点 (5 维只读代码感知工具)<br/>list / search / find_symbol / outline / read"]
    D --> E["compact 节点<br/>(Context Folding 历史窗口自动折叠)"]
    E --> C
    C -->|"探索收敛"| F["validate_and_report 节点<br/>Schema 校验 + 已读窗口核验 + SHA-256 防篡改"]
    F -->|"语法或越界行号错误 (≤1 次)"| G["Bounded Self-Repair<br/>(携带已读边界的无工具契约修正)"]
    G --> F
    F -->|"100% 溯源通过"| H["结构化根因定位报告 + 四阶漏斗遥测"]
```

### 1. 五维代码感知工具链（攻克检索饥饿与阅读偏移）
* **`list_repo_files(path_prefix, glob)`**：支持目录前缀与通配符过滤并返回顶层目录规模分布，消除传统文件列表硬截断导致的大仓库视野盲区。
* **`search_code(query, path_prefix, regex)`**：引入生产源码路径先验权重（核心模块优先于 `CHANGES.md` / `docs/` / `tests/`）与定义行加权排序后再截断，解决按字母序扫描被更新日志挤满结果上限的痛点。
* **`find_symbol(name, kind)` & `outline_file(path)`**：基于 Python `ast`（及多语言结构化正则兜底）提取类、方法、异步函数的签名与精确 `[start_line, end_line]`，使 Agent 能按**完整函数体**精读代码，打通从文件级定位到方法级定位（Method Hit@1）的关键链路。
* **`read_file(path, start_line, end_line)`**：只读安全沙箱读取（拦截路径穿越、符号链接/Windows 重解析点与 `.env` / 凭据文件），自动标注外层所属 AST 符号并记录文件 `SHA-256`。

### 2. 零幻觉证据闭环与双重有界自愈（Evidence Grounding & Bounded Repair）
* **行级已读集合硬校验**：候选结果中每个 `[start_line, end_line]` 区间必须 100% 落在 `read_file` 已读取的行集合内，越界引用直接触发 `unread_source` 拦截。
* **并发修改防脏读（`stale_source`）**：报告生成前对所有已读源码复算 `SHA-256`，防止分析期间代码变更产生错位行号绑定。
* **双重有界单次自愈（Bounded Repair）**：同时覆盖 JSON/Schema 语法错误与轻微行号越界（自动注入已读行区间摘要引导模型做 1 次无工具边界对齐），在不放宽任何证据安全约束的前提下保障端到端交付率。

### 3. 长上下文管理与推理模型适配
* **Context Folding（`compact` 节点）**：当累计工具返回超过字符预算时，自动将早期 `read_file` / `search_code` 工具输出折叠为携带路径、行范围与 `SHA-256` 的轻量索引，内存中保留完整证据树用于最终校验，压降多步推理尾延迟。
* **DeepSeek Thinking 多轮协议与预算熔断**：完整保持多轮 `tool_calls` 所需的 `reasoning_content` 历史，内置 `BudgetGuard`（统计 Prompt Cache 命中率并执行请求数/金额上限硬熔断）。

---

## 二、跨仓库真实缺陷评测与三方消融结果（SWE-bench Lite + Click）

在覆盖 **`pallets/click`、`pallets/flask`、`psf/requests` 三大主流开源库共 12 个真实历史缺陷**（均采用进程物理隔离 Worker 评测，Ground Truth 由官方修复补丁自动提取文件级与 AST 方法级边界）上的实测三方对比（完整报告见 [BENCHMARK_REPORT.md](benchmarks/results/swebench-12/BENCHMARK_REPORT.md)）：

| 核心指标 | V5.2 Legacy 规则基线 | V6 确定性引擎 (BM25 + AST) | **V6 LLM Agent (`deepseek-flash` Thinking)** |
| :--- | :---: | :---: | :---: |
| **端到端完成率** | 12/12 (100.0%) | 12/12 (100.0%) | **12/12 (100.0%)** |
| **File Top-1 准确率** | 1/12 (8.3%) | 6/12 (50.0%) | **10/12 (83.3%)** |
| **File Top-3 准确率** | 5/12 (41.7%) | 9/12 (75.0%) | **12/12 (100.0%)** |
| **MRR（平均倒数排名）** | `0.3278` | `0.5972` | **`0.9167`** |
| **Method Hit@1（方法级首位命中）** | 0/12 (0.0%) | 4/12 (33.3%) | **10/12 (83.3%)** |
| **Method Hit@3（方法级前三命中）** | 0/12 (0.0%) | 4/12 (33.3%) | **12/12 (100.0%)** |
| **关键故障行覆盖率** | 19/187 (10.2%) | 39/187 (20.9%) | **139/187 (74.3%)** |
| **行级引用真实率（零幻觉）** | 3464/3464 (100%) | 2017/2017 (100%) | **1798/1798 (100.0% · 0 幻觉)** |
| **`SOURCE_READING_FAILURE`** | 10 次 | 1 次 (-90%) | **0 次 (-100%)** |

### 分仓库表现与成本遥测（V6 LLM Agent）
* **`pallets/click` (3 例)**：File Top-1 **100%** · Method Hit@1 **100%** · MRR **1.000**
* **`pallets/flask` (3 例)**：File Top-1 **100%** · Method Hit@1 **100%** · MRR **1.000**
* **`psf/requests` (6 例)**：File Top-1 **66.7%** · File Top-3 **100%**（其余 2 例均位列 Rank #2）· MRR **0.833**
* **资源效率**：12 个跨仓库缺陷共计发起 `185` 次模型请求，Prompt Cache 命中 `1,181,056` Tokens（**缓存命中率 43.2%**），单次缺陷定位平均峰值成本仅 **¥0.31**（错峰时段约 **¥0.15**）。

---

## 三、快速开始（Python 3.11+ 即开即用）

### 1. 运行自动化测试集
```bash
python -m unittest discover -s tests -v
```

### 2. 启动本地 SSE 实时可视化工作台
```bash
# 可选：复制 .env.example 为 .env 并填入 API Key 以启用 LLM 多步推理模式
cp .env.example .env
python -m codelens serve --port 8766
```
浏览器打开 `http://127.0.0.1:8766`：
* 支持**一键导入内置示例缺陷库 (`TaskFlow`)**、任意本地代码目录或公开 GitHub 仓库 URL；
* 通过 `Server-Sent Events (SSE)` 实时流式展示状态机每一步工具调用、AST 方法标签与 `SHA-256` 已核验源码片段。

### 3. 命令行单次分析与多进程隔离基准评测
```bash
# 单仓库问题定位（BM25+AST 确定性模式，零 API 消耗）
python -m codelens analyze --repo sample_repo --issue 'File "taskflow/runner.py", line 32, in execute_with_checkpoint: PermissionError on os.unlink' --mode bm25

# 使用大模型多步推理模式（自动启用 BudgetGuard 预算熔断）
python -m codelens analyze --repo sample_repo --issue "..." --mode model --max-cost-cny 1.0

# 复现跨仓库三方评测（先拉取修复前源码快照，再并发运行三方对比）
python scripts/build_swebench_12.py
python -m codelens benchmark --dataset benchmarks/datasets/swebench-12 --output benchmarks/results/swebench-12 --three-way --workers 4 --max-cost-cny 15.0
```

---

## 四、项目目录结构

```text
codelens/
  __init__.py          # 版本信息
  __main__.py          # 统一 CLI 入口 (serve / analyze / benchmark)
  graph.py             # 双后端状态机引擎 (LangGraph 自动绑定 + 零依赖流式 StateGraph)
  ast_index.py         # Python AST 与多语言符号大纲提取、外层方法边界定位
  retrieval.py         # 多层异常栈/反引号标识符提取与 Okapi BM25 源码重排
  repository.py        # 只读安全沙箱与 5 维代码感知工具链
  agent.py             # 4 节点定位状态机 + Context Folding 历史窗口折叠
  diagnosis.py         # diagnosis-v2 输出契约 + 语法/越界行号双重有界自愈
  evidence.py          # 无源码内容泄漏的全链路溯源事件追踪
  model.py             # DeepSeek Thinking 兼容客户端与 BudgetGuard 预算熔断器
  worker.py            # 环境变量清洗与物理隔离评测子进程
  metrics.py           # File/Method 排名指标与四阶故障漏斗归因
  eval_runner.py       # 多进程并发评测池与三方消融报告生成器
  server.py            # 本机安全 HTTP + SSE 实时流式工作台服务
web/                   # 零外部 CDN 依赖的暗色可视化工作台 (严格 CSP self-only)
sample_repo/           # 内置一键演示缺陷仓库 (TaskFlow)
scripts/               # SWE-bench Lite 跨仓库评测集自动构建脚本
benchmarks/            # 12 例跨仓库评测集清单、标准标签与实测三方评测报告
tests/                 # 覆盖安全沙箱、AST、BM25、上下文折叠、有界自愈与 SSE 的单元测试
```
