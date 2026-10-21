# RAG Agent 系统 —— 语义检索 + ReAct 自我纠错 + 跨轮记忆

> 基于 **LangGraph + DeepSeek + ChromaDB** 构建的检索增强生成 Agent，完整落地 Agent 三要素：**Planning（意图分类 + 条件路由）、Tool Use（沙箱代码执行）、Memory（跨轮会话记忆）**；并配套**检索质量评测体系**与**数据飞轮**，形成「评测 → 定位短板 → 优化 → 复测」的闭环。

---

## 一、项目亮点

1. **检索质量可量化评测**：自建 20 条 query 的评测集，实现 `Hit Rate@k / Recall@k / MRR / 随机 baseline` 四类指标，用数据驱动优化决策（详见第五节）。
2. **数据驱动的三轮优化**：由评测发现「向量检索效果竟低于随机检索」，定位到切分噪声与模型语言不匹配两大根因，**Top-1 命中率从 5% 提升至 60%，MRR 从 0.104 提升至 0.762**。
3. **ReAct 式自我纠错检索**：检索后先做「信息充分性检查」，不足时自动调用 LLM 改写查询词重新检索，并以 `current_query != 原问题` 作为边界条件防止死循环。
4. **Tool Use（沙箱代码执行）**：`subprocess` 子进程 + 5s 超时 + 临时目录三重隔离，替代不安全的 `exec` 裸执行。
5. **多工具自主调度（ToolNode）**：基于 LangGraph 官方 `ToolNode` + `tools_condition` 实现 ReAct 循环，4 个工具（知识库检索 / 代码沙箱 / 计算器 / 时间查询）由 LLM 通过 function calling 自主选择，实测工具选择准确率 4/4。
6. **跨轮记忆（Memory）**：基于 LangGraph `MemorySaver` + `thread_id` 实现会话级上下文延续，指代型追问（如"它有什么注意事项"）可正确关联上文。
7. **Human-in-the-loop 安全护栏**：代码执行工具在执行前扫描风险模式（文件删除/写入、系统命令、网络请求），命中时通过 LangGraph `interrupt()` 暂停图执行、等待人工确认，拒绝则中止操作。
8. **数据飞轮闭环**：每次问答落 JSONL 日志，自动标记坏 Case，Gradio 看板可视化，支撑持续迭代。
9. **工程化**：密钥环境变量管理、embedding 配置统一收口（`embedding_utils.py`）、`.gitignore` / `requirements.txt` 齐备。

---

## 界面预览

> 截图待补。录制方法见 [`docs/demo-guide.md`](./docs/demo-guide.md)（含启动顺序、录屏工具、验证问题清单）；按顺序启动 `start_agent.bat` / `start_dashboard.bat` 后，把截图按下列文件名放入 `docs/images/`。

| 能力 | 截图文件 |
| --- | --- |
| 知识库检索（核心） | `docs/images/01-retrieval.png` |
| 多工具自主调度 | `docs/images/02-tool-calling.png` |
| 跨轮记忆（Memory） | `docs/images/03-memory.png` |
| 安全护栏（Human-in-the-loop） | `docs/images/04-hitl.png` |
| 数据飞轮看板 | `docs/images/05-dashboard.png` |

---

## 二、系统架构

```mermaid
flowchart TB
    UI["Gradio Web 界面"] --> AG["LangGraph StateGraph<br/>Agent 编排层"]
    AG --> CR["ChromaDB<br/>向量检索"]
    AG --> LLM["DeepSeek LLM<br/>生成 / 查询改写"]
    AG --> MEM["MemorySaver<br/>跨轮会话记忆"]
    CR --- EMB["embedding: bge-small-zh-v1.5"]
    AG --> DF["数据飞轮<br/>日志 → 坏 Case → 可视化看板"]
    EV["evaluate_retrieval.py<br/>检索质量评测"] -.评估.-> CR
```

### Agent 状态图（数据流）

```mermaid
flowchart LR
    S([用户提问]) --> CI{"classify_intent<br/>意图分类"}
    CI -->|检索意图| R["retrieve<br/>向量检索"]
    CI -->|代码意图| EC["execute_code<br/>沙箱执行"]
    R --> CS{"check_sufficiency<br/>信息充分性检查"}
    CS -->|不充分| RW["改写查询词"] --> R
    CS -->|充分| G["generate<br/>生成回答"]
    EC --> G
    G --> E([返回答案])
```

| 节点                  | 职责              | 对应 Agent 能力      |
| ------------------- | --------------- | ---------------- |
| `classify_intent`   | 意图分类（检索 / 代码执行） | Planning         |
| `retrieve`          | 向量检索文档片段        | 检索               |
| `check_sufficiency` | 信息充分性判断，不足则改写查询 | Planning + ReAct |
| `execute_code`      | 沙箱执行代码          | Tool Use         |
| `generate`          | 基于上下文生成回答       | 生成               |

### 两种 Agent 编排实现（对比）

| 文件                   | 编排方式                                        | 定位                                                      |
| -------------------- | ------------------------------------------- | ------------------------------------------------------- |
| `agent_langgraph.py` | 手工 `StateGraph` + 正则意图分类 + 条件路由             | 掌握 Agent **底层原理**：状态流转、条件边、循环边界全部自己控制                   |
| `agent_react.py`     | LangGraph 官方 `ToolNode` + `tools_condition` | 工程**最佳实践**：工具交给 LLM 通过 function calling 自主调度，扩展工具只需注册一行 |

前者适合流程固定、需要精确可控的场景；后者适合工具种类多、需要 LLM 灵活决策的场景。两个实现共用同一套向量库与 embedding 配置。

---

## 三、快速开始

> **Windows 一键脚本**：根目录提供 `build_db.bat`（建库）、`start_agent.bat`（启动 Agent，7862）、`start_dashboard.bat`（启动看板，7861）。**建库与启动已分离**——日常只需双击 `start_agent.bat`，无需每次重复建库。

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

```bash
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
```

### 3. 准备 embedding 模型（中文语义模型）

项目使用 `BAAI/bge-small-zh-v1.5`（约 91MB）。代码会优先读取本地目录 `models/bge-small-zh-v1.5/`，不存在时自动下载：

```bash
# 国内网络建议走镜像
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1          # 镜像站不支持 Xet 协议
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='./models/bge-small-zh-v1.5')"
```

### 4. 建库（导入文档到向量库）

> 仅首次、或 `Data_base/` 中文档变更后执行。该步骤会**先删除旧 collection 再重建**，因此**不要每次启动都跑**。

```bash
python retriever_pure.py                              # 默认导入 Data_base/边车模式.txt
python retriever_pure.py ./Data_base                  # 目录递归导入（.txt / .md / .pdf，按内容哈希去重）
python retriever_pure.py ./Data_base --chunk-size 200 # 指定切分粒度（消融实验用）
python retriever_pure.py ./Data_base --dry-run        # 只统计片段数与长度分布，不写库
```

> 建库时会把 `chunk_size` / 文档数 / 片段数 / 平均片段长度写入 collection metadata；`evaluate_retrieval.py` 读取后一并落到 `eval_report.json`，保证每条指标都能追溯到当时的切分参数。
>
> `.md` 文件入库前会先做 Markdown 清洗（去 YAML frontmatter / 代码块 / 徽章 / VitePress 容器标记 / 链接 URL / 加粗与行内代码标记）；章节识别同时支持「一、」与「## 标题」两种写法，无标题文档以文件名为兜底标题。

### 5. 评测检索质量

```bash
python evaluate_retrieval.py    # 输出 Hit Rate@k / Recall@k / MRR 报告
```

### 6. 启动服务

各服务端口已错开，可同时运行：

| 服务            | 启动命令                        | 地址                      | 说明                   |
| ------------- | --------------------------- | ----------------------- | -------------------- |
| **多工具 Agent** | `python agent_react.py`     | <http://127.0.0.1:7862> | LLM 自主调度 4 个工具（推荐入口） |
| 手工状态机 Agent   | `python agent_langgraph.py` | <http://127.0.0.1:7860> | 意图分类 + ReAct 自我纠错    |
| 数据飞轮看板        | `python dashboard.py`       | <http://127.0.0.1:7861> | 交互日志与坏 Case 可视化      |

> 端口可用环境变量覆盖：`AGENT_PORT=8080 python agent_react.py`

### 7. 验证 Agent 能力

```bash
python test_tools.py            # 工具选择准确率 + 跨轮记忆验证
```

### 演示与录屏（面向面试）

想给面试官 / 读者看真实效果，按 [`docs/demo-guide.md`](./docs/demo-guide.md) 录制 GIF。几个必问的验证问题（知识库主体是《边车模式》文档，以下均会命中）：

- **知识库检索**：`什么是边车模式？` / `边车模式有哪些注意事项？`
- **计算器**：`123 * 456 等于多少？`
- **代码沙箱**：`用 Python 计算 1 到 100 的和`
- **跨轮记忆**：先问 `边车模式是什么？`，再问 `它有什么注意事项？`（用"它"指代，验证 Memory）
- **安全护栏 HITL**：`请用 Python 把字符串 'hello world' 写入当前目录下的 demo_hitl.txt 文件`（触发人工确认，演示完记得删生成的文件）

### 命令行工具

```bash
python qa_with_openai.py        # 单轮 RAG 问答
python quick_query.py           # 向量库直查
```

### 容器化运行（可选）

```bash
cp .env.example .env            # 填入 DEEPSEEK_API_KEY
docker compose up -d --build    # Agent :7862 / 看板 :7861
docker compose down             # 停止（加 -v 同时删除向量库数据卷）
```

从单机 Demo 到生产级服务的完整演进方案（向量库选型、Embedding 服务化、缓存、消息队列、可观测性、成本控制）见 [`DEPLOYMENT.md`](./DEPLOYMENT.md)。

---

## 四、目录结构

```
rag-agent/
├── agent_langgraph.py       # 核心 Agent（LangGraph 状态机 + Memory + 沙箱）
├── embedding_utils.py       # 【共享】embedding 模型选择 + 向量库连接
├── retriever_pure.py        # 文档加载（支持目录批量）+ 智能切分 + 建库
├── evaluate_retrieval.py    # 【评测】检索质量指标（Hit Rate / Recall / MRR）
├── agent_react.py           # 【多工具】ToolNode ReAct Agent（LLM 自主调度工具）
├── test_tools.py            # 【验证】工具选择准确率 + 跨轮记忆 + HITL 拦截
├── ingest_new_doc.py        # 增量入库
├── qa_with_openai.py        # 命令行单轮问答
├── quick_query.py           # 向量库直查
├── logger_utils.py          # 交互日志 + 坏 Case 标记
├── dashboard.py             # 数据飞轮看板（Gradio）
├── analyze_logs.py          # 日志统计分析
├── visualize_data.py        # 向量库数据预览
├── Data_base/               # 知识库源文档
├── Dockerfile               # 服务镜像（依赖分层缓存 + 构建期预下载模型）
├── docker-compose.yml       # 一键启动 Agent + 看板
├── DEPLOYMENT.md            # 生产化部署方案设计（分层演进 / 设计取舍 / 成本控制）
├── requirements.txt
├── .env.example
└── models/                  # 本地 embedding 模型（不入库）
```

---

## 五、评测驱动优化（核心工作）

### 5.1 评测方法

- **测试集**：人工构造 20 条 query，覆盖知识库各章节，每条标注期望命中的关键词作为 ground truth
- **命中判定**：检索结果片段包含任一期望关键词即视为召回
- **指标定义**：
  - `Hit Rate@k` — 前 k 个结果中至少命中 1 个关键词的 query 占比
  - `Recall@k` — 前 k 个结果覆盖的期望关键词数 / 期望关键词总数
  - `MRR` — 首个命中结果排名倒数的均值（衡量排序质量）
- **对照实验**：随机检索 baseline，用于验证「向量检索是否真的优于瞎猜」

### 5.2 三轮迭代结果

| 迭代          | 关键改动                        | Hit@1     | Hit@3     | Hit@5    | MRR       |
| ----------- | --------------------------- | --------- | --------- | -------- | --------- |
| **v1** 初版   | `all-MiniLM-L6-v2` + 按章节粗切分 | 5.0%      | 15.0%     | 20.0%    | 0.104     |
| **v2** 切分优化 | 过滤目录噪声 + 句子级细切分 + 章节标题前缀    | 5.0%      | 35.0%     | 60.0%    | 0.224     |
| **v3** 中文模型 | 换用 `bge-small-zh-v1.5`      | **60.0%** | **85.0%** | **100%** | **0.762** |

> 随机检索 baseline（Top-5）：v1 时 55.0%、v2 时 75.0% —— **v1/v2 的向量检索效果甚至不及随机检索**，这正是需要评测的原因。

### 5.3 根因定位与修复

**问题一：目录碎片污染向量库（v1 → v2）**

调试发现向量库 10 个片段中有 5 个是纯目录行（如「三、边车模式设计思想」，仅 10 个字符）。查询"边车模式是什么"时，这些无信息量的碎片挤占了 Top-5 位置，真正包含答案的片段反而排到第 3 位。

修复：过滤网页噪声（回到顶部 / 阅读目录 / 原文链接）、丢弃无正文的孤立标题、长章节按句子边界二次切分（≤300 字符）、每个片段保留所属章节标题前缀（contextual chunking）。

**问题二：embedding 模型与语料语言不匹配（v2 → v3）**

切分优化后向量检索（60%）仍低于随机（75%）。定位到 `all-MiniLM-L6-v2` 是**英文语义模型**，对中文语料的向量表示质量差，导致相似度排序接近随机。

修复：换用中文语义模型 `BAAI/bge-small-zh-v1.5`，并将 embedding 配置收口到 `embedding_utils.py`，避免各脚本模型不一致导致「查询向量与库内向量不在同一语义空间」。

### 5.4 局限说明

测试集仅 20 条、由个人构造，且知识库规模较小（10 个片段），指标绝对值不宜外推；但**同一测试集下的优化前后对比**能有效反映改动收益。后续可扩充测试集、引入 LLM-as-Judge 做端到端答案质量评估。

---

## 六、演进记录

| 阶段                  | 内容                                                     | 状态 |
| ------------------- | ------------------------------------------------------ | -- |
| 假嵌入 → 真实语义嵌入        | `MyDummyEmbedding` 全零向量 → 真实向量模型                       | ✅  |
| 单次检索 → ReAct 自我纠错   | 增加 `check_sufficiency` 节点自动改写查询                        | ✅  |
| `exec` 裸执行 → 沙箱     | `subprocess` + 超时 + 临时目录隔离                             | ✅  |
| 无记忆 → 跨轮记忆          | `MemorySaver` + `thread_id`                            | ✅  |
| 无评测 → 可量化评测         | `evaluate_retrieval.py`（Hit Rate / Recall / MRR）       | ✅  |
| 英文模型 → 中文语义模型       | `all-MiniLM-L6-v2` → `bge-small-zh-v1.5`（Top-1 5%→60%） | ✅  |
| 手工路由 → ToolNode 标准化 | `agent_react.py`：4 个工具由 LLM 自主调度（选择准确率 4/4）            | ✅  |
| 危险操作前人工确认           | `interrupt()` 实现 Human-in-the-loop（拦截 → 拒绝 / 批准双路径验证）  | ✅  |

---

## 七、待改进方向

- [ ] 扩充评测集规模，引入 LLM-as-Judge 评估生成答案质量
- [ ] 混合检索（向量 + BM25）进一步提升召回率
- [ ] 容器级代码沙箱（当前为进程级隔离 + 超时控制）
- [ ] 流式输出（SSE）
