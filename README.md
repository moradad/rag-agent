# RAG Agent：受限环境运维知识助手技术样板

> 本地优先的 RAG / Agent 工程样板：以 **FastAPI 中文文档**与**运维工单知识库**为双场景，使用 **LangGraph + ChromaDB + bge-small-zh-v1.5** 完成检索、工具调用、会话记忆、结构化过滤与 HTTP/SSE 服务化。
>
> 当前主线是“**API 服务优先，双场景可验证，demo/offline 双 Profile 展示受限环境适配能力**”。域名、服务器与 ICP 备案暂缓，先把本地能力、评测、安全与可观测性做扎实。

---

## 一、项目定位

本项目回答的问题是：**如何把一个 RAG Demo 做成可复用、可评测、可接入前端/MCP 的本地服务**。

当前版本有两个并列场景：

| 场景 | 语料 | 集合 | 用途 |
|---|---|---|---|
| `fastapi` | `Data_base/fastapi-zh/`，FastAPI 官方中文文档，commit `05e6df7`，MIT | `fastapi_zh` | 保留原有工程基线与历史指标 |
| `ops` | `Data_base/ops-kb-sample/`，故障手册、SOP、模拟工单、系统台账，全部公开/自建脱敏 | `ops_kb` | 展示垂直场景、结构化过滤、脱敏审计与离线适配 |

共同底座：

- 检索栈：ChromaDB + `BAAI/bge-small-zh-v1.5`。
- 生成栈：DeepSeek 或本地 OpenAI 兼容端点（Ollama / vLLM / LM Studio）。
- Agent 栈：LangGraph `StateGraph` + `ToolNode` + `tools_condition` + `MemorySaver`。
- 双 Profile：`demo` 用云端 LLM 便于公开验证；`offline` 只替换 LLM 端点与环境变量，证明受限内网适配能力。
- **没有通用联网搜索工具**：调用 LLM API 不等于“联网核实”；模型内置知识必须显式标注“未联网核实，可能过期”。
- 公网部署、鉴权、多租户、容器级沙箱尚未完成；默认只绑定 `127.0.0.1`。
- 本项目是跳槽资产与技术样板，不是政企交付项目；不接真实内部资料、不驻场。

---

## 二、能力矩阵

| 能力 | 状态 | 说明 |
|---|---|---|
| 本地向量库检索 | 已完成 | ChromaDB + bge-small-zh-v1.5，支持 `source_path` 溯源 |
| Markdown 语料清洗 | 已完成 | 去 frontmatter / 徽章 / VitePress 容器；API 文档用 `--keep-code` 保留代码标识符 |
| 多工具 Agent | 已完成 | 知识库检索、Python 沙箱、计算器、时间查询，由 LLM 自主选择 |
| Human-in-the-loop | 已完成 | 危险代码执行前 `interrupt()`，支持人工确认 / 拒绝 |
| 会话隔离 | 已完成 | 服务端签发 HMAC 会话令牌，前端用 `X-Session-Token` 传递 |
| HTTP 服务 | 已完成 | FastAPI：`/chat`、`/health`、`/feedback`、`/metrics`、`/session` |
| SSE 流式输出 | 已完成 | `/chat/stream` 输出 `token` / `tool` / `interrupt` / `error` / `done` |
| 前端聊天页 | 已完成 | `/` 返回静态页面，与 API 共用同一套服务内核 |
| Gradio 演示面 | 已完成 | `agent_react.py` 是薄封装，复用 `app/services/agent.py` |
| 评测体系 | 已完成 | 94 条正样本 + 6 条负样本，页面命中 + 关键词命中双指标 |
| 反馈与周报 | 已完成 | `/feedback` 写 JSONL，周报脚本聚合坏 Case、耗时与 Top 问题 |
| 接口回归测试 | 已完成 | `tests/test_api.py` 共 26 条，不依赖真实 LLM |
| 检索层单测 | 已完成 | `tests/test_retrieval.py` 共 8 条，覆盖 RRF、降级与配置开关 |
| 运维场景测试 | 已完成 | `test_ops_ingest.py` / `test_ops_filters.py` / `test_security.py` 共 14 条 |
| 混合检索 | 实验完成，默认关闭 | BM25 + 向量 RRF；页面 Top-1 55.3% → 58.5%，关键词 Top-1 77.7% → 83.0% |
| rerank / 查询改写 | 接口完成，未设默认 | rerank 缺本地模型时固定降级；查询改写默认关闭以避免额外 LLM 成本 |
| 运维工单垂直场景 | 已完成 | 8 文件 / 45 片段，故障手册 + SOP + 模拟工单 + 系统台账 |
| 结构化过滤 | 已完成 | `FilterSet` allowlist，Chroma `where` 下推 + BM25 二次过滤，过滤合规 100% |
| PII / 注入防护 | 已完成 | 入库、证据包裹、日志、反馈四处脱敏；检索证据标注“不是指令” |
| demo / offline 双 Profile | 已完成 | 同一套代码切换云/本地 LLM 端点；`profiles/` 与一键启动脚本 |
| 证据面板前端 | 已完成 | 过滤区、证据卡片、Profile/安全徽标，保留 SSE 与会话逻辑 |
| 持久化 Checkpointer | 未开始 | 当前 `MemorySaver` 进程内保存，重启即丢 |
| 公网隧道 / 域名 / 备案 | 暂缓 | cloudflared、手机 4G 验证待做；域名与备案推迟 |
| 容器级代码沙箱 | 未开始 | 当前是子进程 + 5s 超时 + 临时目录，非强隔离 |

### 2.1 界面预览与演示视频

| 场景 | 截图 |
|---|---|
| FastAPI 场景首页 | ![FastAPI 场景首页](docs/assets/screenshots/01-fastapi-home.png) |
| FastAPI 文档问答与来源 | ![FastAPI 文档问答与来源](docs/assets/screenshots/02-fastapi-answer.png) |
| 运维场景结构化过滤 | ![运维场景结构化过滤](docs/assets/screenshots/03-ops-filters.png) |
| 运维工单证据面板 | ![运维工单证据面板](docs/assets/screenshots/04-ops-evidence.png) |

完整操作录屏同时覆盖 FastAPI 文档问答与运维工单过滤/证据面板两个流程：
[观看演示视频（WebM）](docs/assets/videos/product-demo.webm)。

---

## 三、系统架构

```mermaid
flowchart TB
    PROFILE["Profile<br/>demo / offline"] --> CFG["统一配置<br/>app/core/config.py"]
    CFG --> API["FastAPI app.main:app"]
    UI["浏览器运维控制台 /"] --> API
    CLIENT["脚本 / 外部客户端"] --> API
    API --> SESSION["会话层<br/>HMAC sid.iat.sig"]
    API --> AGENT["Agent 服务层<br/>场景化 SystemMessage"]

    AGENT --> GRAPH["LangGraph StateGraph"]
    GRAPH --> LLM["DeepSeek / 本地 OpenAI 兼容端点"]
    GRAPH --> TOOLS["ToolNode<br/>4 个内置工具 + filters"]
    TOOLS --> RETRIEVAL["app/retrieval<br/>向量 / BM25+RRF / filters / rerank"]
    RETRIEVAL --> SEC["app/security<br/>PII 脱敏 / 注入防护"]
    RETRIEVAL --> CHROMA["ChromaDB<br/>fastapi_zh / ops_kb"]
    CHROMA --> EMB["bge-small-zh-v1.5"]

    API --> LOG["logs/*.jsonl（脱敏）"]
    API --> FB["logs/feedback.jsonl（脱敏）"]
    FB --> REPORT["scripts/weekly_report.py<br/>坏 Case / 周报"]
    EV1["eval/eval_seed.py"] -.FastAPI 评测.-> CHROMA
    EV2["eval/eval_ops.py"] -.运维评测.-> CHROMA
```

### Agent 图

当前 Agent 采用 LangGraph 官方 ToolNode 循环：

```mermaid
flowchart LR
    S([用户提问]) --> A["agent<br/>LLM + SystemMessage"]
    A -->|调用工具| T["tools<br/>ToolNode"]
    T --> A
    A -->|直接回答| E([返回答案])
```

工具列表：

| 工具 | 用途 |
|---|---|
| `search_knowledge_base` | 检索本地知识库，输出来源 `source_path` |
| `execute_python_code` | 子进程执行 Python，危险操作触发人工确认 |
| `calculator` | 白名单字符的轻量算术计算 |
| `get_current_time` | 当前日期时间 |

`app/tools/registry.py` 保存工具 name / description / parameters schema，为后续 MCP Server 预留接口。

---

## 四、快速开始

### 1. 安装依赖

```powershell
pip install -r requirements.txt
```

> 评测脚本读取 YAML，需要 `PyYAML`；如环境未自带，可额外执行 `pip install pyyaml`。

### 2. 配置环境变量

```powershell
copy .env.example .env
```

至少填入：

```dotenv
DEEPSEEK_API_KEY=sk-...
COLLECTION_NAME=fastapi_zh
SESSION_SECRET=用 python -c "import secrets; print(secrets.token_hex(32))" 生成
SESSION_TTL_SECONDS=86400
SESSION_STRICT=0
```

说明：

- `SESSION_SECRET` 不填时进程启动随机生成，重启后旧会话失效，与 `MemorySaver` 行为一致。
- `SESSION_STRICT=1` 会关闭旧 `thread_id` 兼容，只接受服务端签发会话。
- `RETRIEVAL_MAX_DISTANCE` 默认不设置；阈值 `0.30` 会显著降低页面命中，见 `eval/threshold_report.md`。
- `RETRIEVAL_MODE=vector|hybrid` 默认 `vector`；`RERANK_ENABLED` / `QUERY_REWRITE_ENABLED` 默认 `0`。M4 实验显示 hybrid 有收益，但 Gate 1 未达，暂不设为默认。
- `RETRIEVAL_TOP_K` 默认 5；运维演示 profile 设为 8，避免“处理步骤”片段排在 Top-5 之外被漏掉。

### 3. 准备 embedding 模型

优先读取 `models/bge-small-zh-v1.5/`，不存在时自动下载。国内网络建议：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DISABLE_XET = "1"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='./models/bge-small-zh-v1.5')"
```

### 4. 建库

FastAPI 中文文档必须开启 `--keep-code`，否则 `CORSMiddleware`、`APIRouter`、`response_model` 等只出现在代码块里的标识符不会入库。

```powershell
python retriever_pure.py .\Data_base\fastapi-zh --chunk-size 300 --keep-code
```

可选：

```powershell
python retriever_pure.py .\Data_base\fastapi-zh --chunk-size 300 --keep-code --dry-run
python eval\validate_dataset.py --collection fastapi_zh
```

> 注意：`build_db.bat` 当前仍执行 `python retriever_pure.py`，**没有带 `--keep-code`**。重建当前 FastAPI 语料时请优先使用上面的手动命令。
>
> 建库会删除并重建 collection，只在首次或文档变更后执行。

运维工单知识库使用独立 collection，不覆盖上面的 FastAPI 库：

```powershell
python scripts\build_ops_kb.py --recreate
```

### 5. 启动服务

```powershell
start_api.bat
```

打开：

- 聊天页：<http://127.0.0.1:8000/>
- 服务信息：<http://127.0.0.1:8000/api>
- 运维过滤 schema：<http://127.0.0.1:8000/ops/schema>
- Swagger：<http://127.0.0.1:8000/docs>

双 Profile 启动：

```powershell
scripts\start_demo.bat       # 云 LLM + 运维场景，便于公开验证
scripts\start_offline.bat    # 本地 LLM + 运维场景，需先启动 Ollama
```

其他入口：

```powershell
start_agent.bat        # Gradio 演示，端口 7862
start_dashboard.bat    # 数据飞轮看板，端口 7861
```

### 6. 运行测试

```powershell
python -m pytest tests -q
```

当前 48 条测试覆盖根路由、健康检查、统一错误、会话签发 / Cookie / 401、双会话隔离、SSE 事件、工具事件、限流、反馈、prompt 边界、混合检索 / RRF / 降级、运维语料解析、结构化过滤、PII 脱敏与注入防护。

---

## 五、HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 静态聊天页 |
| GET | `/api` | 服务信息、profile、scene 与过滤字段 schema |
| GET | `/ops/schema` | 运维场景过滤字段与集合说明 |
| GET | `/docs` | 本地 Swagger UI，避免 CDN 卡顿 |
| GET | `/session` | 签发新会话，响应头与 Cookie 同时下发 |
| GET | `/health` | 探活；不加载模型、不调用 LLM |
| GET | `/metrics` | 演示环境用量聚合 |
| POST | `/chat` | 单次问答；触发 HITL 时返回 `status=interrupted` |
| POST | `/chat/stream` | SSE 流式问答 |
| POST | `/feedback` | 记录反馈，需带 `request_id` |

### 普通聊天示例

```powershell
$session = (Invoke-RestMethod -Uri http://127.0.0.1:8000/session -Method Post).session_id
$body = @{ message = "FastAPI 里怎么做路径参数？"; session = $session } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body $body

# 运维场景：显式传 scene / profile / filters
$opsBody = @{
  message = "payment-api 超时怎么定位？"
  scene = "ops"
  profile = "demo"
  filters = @{ system = "支付系统"; severity = "P1" }
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body $opsBody
```

### SSE 事件

`/chat/stream` 输出事件：

- `token`：增量文本；
- `tool`：工具调用与结果预览；
- `interrupt`：HITL 确认请求；
- `error`：错误信息；
- `done`：收尾，带 `thread_id`、`request_id`、`profile`、`scene` 与 `filters`。

所有响应都带 `X-Request-ID` 与 `X-Elapsed-Ms`，便于排查耗时与串联日志。

---

## 六、会话与记忆

会话令牌格式：`sid.iat.sig`。

- `sid`：MemorySaver 的 `thread_id`；
- `iat`：签发时间戳，用于 TTL；
- `sig`：HMAC-SHA256 签名。

规则：

1. 前端调用 `/session` 获取令牌，请求 `/chat` 或 `/chat/stream` 时放入 `X-Session-Token`。
2. 显式传入无效令牌返回 `401 invalid_session`，不会静默换会话。
3. Cookie `rag_session` 无效时忽略并重签，避免过期 Cookie 锁死用户。
4. 旧客户端只传 `thread_id` 时映射到 `legacy:{id}`；生产可设 `SESSION_STRICT=1` 关闭兼容。
5. 记忆仍是进程内 `MemorySaver`：服务重启后丢失；跨副本共享需要后续接 Redis checkpointer。

前端还区分两类回答：

- 来自知识库：显示来源徽标；
- 来自模型内置知识：显示“模型内置知识 · 未联网”，避免误认为实时检索结果。

---

## 七、评测与基线

### 7.1 当前口径

当前评测集维护在 `eval/datasets/seed.yaml`，以 `cases` / `negatives` 条目为准：**94 条正样本 + 6 条负样本**。

评测指标分两层：

| 指标 | 含义 |
|---|---|
| `file_hit@k` | Top-k 是否包含目标文件片段，衡量“页面找对没有” |
| `file_mrr` | 首个目标文件片段排名倒数的均值 |
| `keyword_hit@k` | Top-k 是否包含答案关键词，衡量“片段选对没有” |
| `keyword_recall@k` | 期望关键词被覆盖的比例 |
| `keyword_mrr` | 首个关键词命中片段排名倒数的均值 |

运行：

```powershell
$env:COLLECTION_NAME = "fastapi_zh"
$env:PYTHONIOENCODING = "utf-8"
python eval\eval_seed.py --collection fastapi_zh
```

### 7.2 当前评测结果

`eval/seed_report.json`，2026-11-25，collection `fastapi_zh`，124 篇文档 / 1389 片段。

| 指标 | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|
| 页面命中 file-hit | 55.3% | 67.0% | 81.9% |
| 页面 MRR | 0.553 | 0.605 | 0.639 |
| 关键词命中 | 77.7% | 87.2% | 92.6% |
| 关键词 Recall | 57.8% | 70.9% | 78.9% |
| 关键词 MRR | 0.777 | 0.817 | 0.829 |

随机基线（Top-5）：页面命中 6.4%，关键词命中 34.0%，Recall 16.3%。

关键观察：Top-1 页面命中 55.3%，比关键词命中 77.7% 低约 22pt，说明一部分“命中”来自错误页面；这是 M4 做 BM25、rerank、查询改写的直接依据。

### 7.3 M4 多模式实验

```powershell
python eval\eval_seed.py --collection fastapi_zh --modes vector,hybrid,hybrid+rerank --report eval\m4_report.json
```

`eval/m4_report.json` / `eval/m4_report.md` 为独立报告，不覆盖 `seed_report.json`。

| 指标 | vector | hybrid | 变化 |
|---|---:|---:|---:|
| 页面 Top-1 | 55.3% | 58.5% | +3.2pt |
| 页面 Top-3 | 67.0% | 78.7% | +11.7pt |
| 页面 Top-5 | 81.9% | 85.1% | +3.2pt |
| 关键词 Top-1 | 77.7% | 83.0% | +5.3pt |
| 关键词 Top-5 | 92.6% | 94.7% | +2.1pt |
| 关键词 MRR@5 | 0.829 | 0.874 | +0.045 |

`hybrid+rerank` 本次因本地缺少 CrossEncoder 模型，固定降级为 `hybrid`，指标一致；这只验证降级路径，不代表重排收益。查询改写已实现但默认关闭，未跑全量基线。Gate 1（页面 Top-1 ≥70%）仍未通过，因此默认模式保持 `vector`；可用 `RETRIEVAL_MODE=hybrid` 显式启用实验。

### 7.4 运维工单场景评测

```powershell
python eval\eval_ops.py --collection ops_kb --modes vector,hybrid
```

独立报告：`eval/ops_seed_report.json` / `eval/ops_seed_report.md`。12 条正样本 + 3 条负样本。

| 模式 | 页面 Top-1 | 页面 Top-3 | 关键词 Top-1 | 关键词 Top-5 | 过滤合规 Top-5 | PII 残留 |
|---|---:|---:|---:|---:|---:|---:|
| vector | 75.0% | 100% | 100% | 100% | 100% | 0 |
| hybrid | 75.0% | 100% | 100% | 100% | 100% | 0 |

> 题目由脱敏语料派生，偏易；该报告证明场景链路、过滤、脱敏与独立基线有效，不代表真实生产效果。

### 7.5 历史基线（存档，不可与当前版本直接比较）

| 版本 | 语料 / 数据集 | 结果 | 状态 |
|---|---|---|---|
| v0《边车模式》 | 旧小语料，20 条 query | Top-1 5% → 60%，Top-3 15% → 85%，Top-5 20% → 100%，MRR 0.104 → 0.762 | **历史基线**：旧语料，不能代表当前 FastAPI 服务 |
| v0.1 FastAPI | 20 条种子题，语料修复后、检索优化前 | Top-1 40%，Top-3 55%，Top-5 75%，MRR 0.512 | **历史基线**：用于记录 `--keep-code` 修复后的起点 |
| v0.2 FastAPI | 94 正样本 + 6 负样本 | 见 7.2 | 当前基线 |

> v0《边车模式》里“向量检索低于随机基线”的结论推动了语料清洗与中文 embedding 选型，但那些绝对数值只适用于旧语料，不应写入当前项目成绩。

### 7.6 辅助实验

```powershell
python eval\calibrate_threshold.py --collection fastapi_zh
python scripts\ab_compare.py
python eval\validate_dataset.py --collection fastapi_zh
```

- `eval/threshold_report.md`：阈值实验；`0.30` 能拒多数负样本，但页面 Hit@3 从 67% 掉到 34%，因此默认关闭。
- `eval/ab_report.md`：裸 DeepSeek API vs 本系统；系统在“未收录拒答”和“危险操作中断”上更有工程优势。
- `eval/real_questions.jsonl`：真实用户提问暂存，不自动并入基线，后续用于替换部分种子题。

---

## 八、数据飞轮

每次问答落 `logs/YYYY-MM-DD.jsonl`，反馈落 `logs/feedback.jsonl`。

```powershell
python scripts\badcase.py --max-rating 3 --output logs\badcases.md
python scripts\weekly_report.py --days 7
```

周报包含：总提问、唯一会话、拒答、坏 Case、平均 / P95 耗时、工具调用、Top 问题和下周一个改动。报告只聚合，不写回答正文。

已有报告：`docs/reports/2026-W48.md`。

---

## 九、目录结构

```text
rag-agent/
├── app/
│   ├── main.py                 # FastAPI 入口：/session、/chat、/chat/stream、/ops/schema 等
│   ├── core/config.py          # 惰性配置：profile、scene、检索与安全开关
│   ├── services/agent.py       # LangGraph 构建与缓存，按场景注入 prompt
│   ├── services/session.py     # HMAC 会话签发与校验
│   ├── services/feedback.py    # 反馈落盘（含 PII 脱敏）
│   ├── services/usage.py       # 演示限流与用量统计
│   ├── tools/builtin.py        # 4 个工具 + 场景化 SystemMessage + filters 工具参数
│   ├── tools/registry.py       # 工具元数据，预留 MCP
│   ├── retrieval/              # 向量 / BM25+RRF / filters / rerank / 查询改写
│   ├── security/               # PII 脱敏 + prompt injection 防护
│   └── static/                 # index.html 运维控制台 + ops-console.css
├── Data_base/
│   ├── fastapi-zh/             # FastAPI 中文文档语料
│   └── ops-kb-sample/          # runbooks / sop / tickets / assets（公开/自建脱敏）
├── profiles/
│   ├── demo.env                # 联网演示档
│   └── offline.env             # 离线适配档
├── eval/
│   ├── datasets/seed.yaml      # FastAPI 94 正样本 + 6 负样本
│   ├── datasets/ops_seed.yaml  # 运维 12 正样本 + 3 负样本
│   ├── eval_seed.py            # FastAPI 双指标 + 多模式评测
│   ├── eval_ops.py             # 运维场景评测：召回/过滤/溯源/PII
│   ├── validate_dataset.py     # 数据集合法性校验
│   ├── calibrate_threshold.py  # 阈值校准
│   ├── seed_report.json        # v0.2 历史基线，保持不动
│   ├── m4_report.json / md     # M4 独立实验报告
│   ├── ops_seed_report.json/md # 运维场景独立报告
│   └── real_questions.jsonl    # 真实提问暂存
├── scripts/
│   ├── build_ops_kb.py         # 运维语料解析与入库
│   ├── start_demo.bat          # 一键联网演示
│   ├── start_offline.bat       # 一键离线 profile
│   ├── ab_compare.py / badcase.py / check_provider.py / weekly_report.py
├── tests/
│   ├── test_api.py             # 26 条接口回归测试
│   ├── test_retrieval.py       # 8 条检索层单测
│   ├── test_ops_ingest.py      # 运维语料解析
│   ├── test_ops_filters.py     # 结构化过滤
│   └── test_security.py        # 脱敏与注入防护
├── docs/
│   ├── ops-kb-demo.md          # 运维场景演示说明
│   ├── profile-comparison.md   # demo/offline 差异
│   ├── build-log.md            # B01–B19 优化日志
│   ├── demo-guide.md / public-demo.md / seed-users.md / offline-mode.md
│   ├── career/                 # 定位、路线、执行、合规、评测设计
│   └── reports/                # 周报
├── retriever_pure.py           # FastAPI 建库与 Markdown 清洗，支持 --keep-code
├── embedding_utils.py          # Embedding 与 Chroma 客户端单例
├── agent_react.py              # Gradio 演示薄封装
├── dashboard.py                # 数据飞轮看板
├── start_api.bat / start_agent.bat / start_dashboard.bat
├── build_db.bat                # FastAPI 默认建库脚本；当前不含 --keep-code
├── docker-compose.yml          # 仅包含 Gradio Agent + 看板，未包含 API 服务
├── DEPLOYMENT.md
├── requirements.txt
└── .env.example
```

---

## 十、边界与路线图

### 当前边界

- 不是联网搜索助手；没有网页搜索工具。
- 两个知识库都只覆盖公开/自建脱敏语料；FastAPI 缺页（如中文 `api-key`）应按“未收录”处理。
- 运维场景是技术样板，不是真实政企交付：不接真实内部资料、不驻场、不做私有化安装包。
- 离线档不内嵌模型权重，只提供配置与启动脚本；需自行准备本地模型服务。
- 代码沙箱是进程级隔离，不是容器级强隔离。
- 服务默认无鉴权、无 CORS、无多租户；仅限本机或可信隧道。
- Docker Compose 当前没有把 FastAPI API 服务容器化。

### 下一步优先级

1. **运维场景真实化**：用公开技术社区的工单/故障帖替换部分派生题；补更多系统与组件。
2. **离线档验收**：在真正无网环境跑 `start_offline.bat`，记录 provider、延迟与答案质量差异。
3. **M4 复测与验收**：下载本地 rerank 模型复测；达到页面 Top-1 ≥70% 后再把 `hybrid` 设为默认。
4. **端到端评估**：RAGAS 或 LLM-as-Judge，补答案质量与幻觉率指标。
5. **服务化补齐**：Redis checkpointer、API 容器化、鉴权与 CORS 策略。
6. **公网验证与合规**：cloudflared 隧道与手机 4G 访问；域名/备案继续推迟；纸质合同材料待提供后按 `docs/career/06-compliance.md` 分析。

---

## 十一、文档索引

- 优化日志：`docs/build-log.md`
- 运维场景演示：`docs/ops-kb-demo.md`
- 双 Profile 对比：`docs/profile-comparison.md`
- 演示录制：`docs/demo-guide.md`
- 公开演示：`docs/public-demo.md`
- 种子用户：`docs/seed-users.md`
- 离线模式：`docs/offline-mode.md`
- 产品化 backlog：`docs/career/05-productization-backlog.md`
- 合规清单：`docs/career/06-compliance.md`
- 语料与评测设计：`docs/career/08-corpus-and-eval-seed.md`
- A/B 对照：`eval/ab_report.md`
- M4 多模式实验：`eval/m4_report.md`
- 运维场景评测：`eval/ops_seed_report.md`
- 阈值实验：`eval/threshold_report.md`
- 周报：`docs/reports/2026-W48.md`
