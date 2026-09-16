# RAG Agent 系统 —— 语义检索 + ReAct 自我纠错 + 跨轮记忆

> 基于 **LangGraph + DeepSeek + ChromaDB** 构建的检索增强生成 Agent，完整落地岗位要求的 Agent 三要素：**Planning（意图分类 + 条件路由）、Tool Use（沙箱代码执行）、Memory（跨轮对话记忆）**，并配套**数据飞轮**（日志采集 → 坏 Case 自动标记 → 可视化看板）实现质量的持续改进。

---

## 一、项目亮点

1. **ReAct 式自我纠错检索**：Agent 在检索后先做"信息充分性检查"，信息不足时自动调用 LLM 改写查询词重新检索，而非一次性 RAG 的"搜一次就生成"。
2. **Tool Use（代码执行工具）**：支持执行代码块 / 算式，采用 `subprocess` 子进程 + 超时 + 临时目录三重隔离，替代不安全的 `exec` 裸执行。
3. **跨轮对话记忆（Memory）**：基于 LangGraph `MemorySaver` + `thread_id` 实现会话级记忆，同一会话内上下文延续。
4. **真实语义嵌入**：从"假嵌入"演进到 `all-MiniLM-L6-v2` 真实向量模型，支持 PDF/TXT 双格式、章节聚合 + 代码行聚合的智能切分。
5. **数据飞轮闭环**：每次问答记录路由、上下文长度、回答质量，自动标记坏 Case，Gradio 看板可视化，支撑质量评估与持续迭代。
6. **工程化交付**：密钥环境变量管理、`.gitignore`、`requirements.txt`，全流程可复现。

---

## 二、系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Gradio Web 界面                         │
└──────────────────────────┬──────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │ LangGraph    │  Agent 编排（状态机）
                    │  StateGraph  │
                    └──────┬──────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
 ┌──────▼──────┐   ┌───────▼───────┐   ┌──────▼──────┐
 │ ChromaDB    │   │ DeepSeek LLM  │   │ MemorySaver │
 │ 向量检索     │   │ 生成/改写查询  │   │ 跨轮记忆     │
 └─────────────┘   └───────────────┘   └─────────────┘
        │
        │  (embedding: all-MiniLM-L6-v2)
        │
 ┌──────▼──────────────────────────────────────────────┐
 │ 数据飞轮：logger_utils → logs/*.jsonl → dashboard   │
 └─────────────────────────────────────────────────────┘
```

### Agent 状态图（数据流）

```
classify_intent ──┬──> retrieve ──> check_sufficiency ──┬──> generate ──> END
                  │                        │ (信息不足)  │
                  │                        └──> rewrite ─┘
                  └──> execute_code ──────────────────────┘
```

| 节点 | 职责 | 对应 Agent 能力 |
|---|---|---|
| `classify_intent` | 意图分类（检索 / 代码执行） | Planning |
| `retrieve` | 向量检索文档片段 | 检索 |
| `check_sufficiency` | 信息充分性判断，不足则改写查询 | Planning + ReAct |
| `execute_code` | 沙箱执行代码 | Tool Use |
| `generate` | 基于上下文生成回答 | 生成 |

---

## 三、快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

```bash
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
```

### 3. 建库（导入文档到向量库）

```bash
python retriever_pure.py        # 默认导入 Data_base/边车模式.txt
```

### 4. 启动 Web 界面

```bash
python agent_langgraph.py       # 启动 Gradio 界面
```

### 5. （可选）查看数据看板

```bash
python dashboard.py             # 数据飞轮可视化看板
```

### 命令行快速问答

```bash
python qa_with_openai.py        # 单轮 RAG 问答
python quick_query.py           # 直接查询向量库
```

---

## 四、目录结构

```
Rag_14Days/
├── agent_langgraph.py     # 核心 Agent（LangGraph 状态机 + Memory + 沙箱）
├── retriever_pure.py      # 文档加载 + 切分 + 建库
├── ingest_new_doc.py      # 增量入库
├── qa_with_openai.py      # 命令行单轮问答
├── quick_query.py         # 向量库直查
├── logger_utils.py        # 交互日志 + 坏 Case 标记
├── dashboard.py           # 数据飞轮看板（Gradio）
├── analyze_logs.py        # 日志统计分析
├── visualize_data.py      # 向量库数据预览
├── requirements.txt       # 依赖清单
├── .env.example           # 环境变量模板
└── Data_base/             # 知识库源文档
```

---

## 五、演进记录（学习路径）

| 阶段 | 内容 | 状态 |
|---|---|---|
| 假嵌入 → 真实语义嵌入 | `MyDummyEmbedding` 全零向量 → `all-MiniLM-L6-v2` | ✅ 完成 |
| 单次检索 → ReAct 自我纠错 | 增加 `check_sufficiency` 节点，信息不足自动改写查询 | ✅ 完成 |
| `exec` 裸执行 → 沙箱 | `subprocess` + 超时 + 临时目录隔离 | ✅ 完成 |
| 无记忆 → 跨轮记忆 | `MemorySaver` + `thread_id` | ✅ 完成 |
| 外部工具扩展 | 接入搜索引擎 / Shell（规划中） | 🚧 待做 |

---

## 六、待改进方向

- [ ] 引入 LangGraph `ToolNode` 设计模式，标准化工具接入
- [ ] 增加 `Human-in-the-loop`（危险操作前人工确认）
- [ ] 检索质量评估指标（Recall@k / Hit Rate）
- [ ] 流式输出（SSE）
