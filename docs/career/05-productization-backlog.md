# 05 · 仓库改造 Backlog（从"能演示"到"能被验证"）

> 目标变了：不再追求"能交付给客户"，而是"面试官能自己点开、跑起来、看到数据"。
> 因此优先级从「多租户 + 私有化交付」改为「公网可用 + 效果可量化 + 反馈闭环」。
> 原则：**只做能写进文章、能讲进面试的改造**。

---

## 一、现状盘点（改造依据）

| 文件 | 现状 | 与"可验证"目标的冲突 |
|---|---|---|
| `embedding_utils.py` | 单例 embedding + 单一 `COLLECTION_NAME`；`PersistentClient` 本地文件 | 无法多库切换；无法接远程 embedding 服务 |
| `agent_react.py` | 已改为薄封装：工具与图迁到 `app/`，仅保留 Gradio 交互与 HITL 恢复 | 公网部署与鉴权属后续步骤 |
| `agent_langgraph.py` | 同上，手工状态机版本 | 同上 |
| `retriever_pure.py` | CLI 建库、参数化切分、写 collection metadata | 无知识库版本管理，线上更新语料有风险 |
| `ingest_new_doc.py` | 时间戳 ID、无内容哈希去重、无 metadata；`chunk_text` 与 `retriever_pure.py` **逻辑重复** | 重复入库稀释召回；两套切分迟早不一致 |
| `evaluate_retrieval.py` | `TEST_SET` 硬编码 20 条；只算检索指标；写 `eval_report.json` | 样本太少，指标不可信；报告不适合对外展示 |
| `logger_utils.py` | 按天写 JSONL；无脱敏、无轮转、无 request_id | 公网场景有隐私风险；排障困难 |
| `docker-compose.yml` | Agent + 看板两服务，Chroma 与 logs 挂卷 | 无反向代理、无限额、无 HTTPS、无成本控制 |

三个关键耦合点（✅ 已在 P0-2 拆除）：

- 导入即校验 Key、即连库、即编译图 → 已迁到 `app/services/agent.py:build_agent()`，只在调用时执行；
- 工具与提示词写死在入口文件 → 已迁到 `app/tools/builtin.py`，检索工具用 `build_tools(collection)` 注入；
- 只有 Gradio 一种出口 → 已新增 `app/main.py`（HTTP + SSE），Gradio 变为薄封装。

---

## 二、P0：让项目"能被验证"（约 76h）

| ID | 版本 | 改造项 | 具体内容 | 工时 | 验收标准 |
|---|---|---|---|---|---|
| P0-1 | v1 | 公网化部署与限额 | `ops/`：轻量云 2C4G、Docker Compose、Caddy/Nginx 自动 HTTPS、域名、邀请码准入、按 IP 限流、按日 token 硬上限、每日成本落表；国内服务器需先完成 ICP 备案 | 16h | ✅ 临时隧道 + 限流 + `/metrics` + 服务端会话已通；⏳ 域名 / ICP 备案 / HTTPS 待启动 |
| P0-2 | v1 | FastAPI + SSE ✅ 本地完成 | 已完成 `app/main.py`（`/chat`、`/chat/stream`、`/health`）、`app/services/agent.py`（`build_agent` / `get_agent`）、工具注册表；`/metrics` 未做，留 P1-1；待公网联调 | 20h | ✅ SSE 逐字输出（TestClient 验证）；✅ 导入模块不联网、不报错 |
| P0-3 | v1（M4 已实现，未设默认） | 混合检索 ✅ | `app/retrieval/hybrid.py`：BM25 + 向量召回用 RRF（k=60）融合；`rank_bm25` / `jieba` 可选，缺失时内置降级；页面 Top-1 55.3% → 58.5%，关键词 Top-1 77.7% → 83.0% | 12h | ⚠️ Gate 1 页面 Top-1 ≥70% 未达；实现完成但默认仍为 vector |
| P0-4 | v1（M4 接口完成） | Rerank ⏳ | `app/retrieval/rerank.py`：CrossEncoder 对 Top-50 重排；模型缺失时固定降级且只警告一次；本地无 rerank 模型，收益未验证 | 8h | ✅ 降级路径验证；⏳ 下载模型后需复测重排收益 |
| P0-5 | v2 | 反馈闭环 ✅ API 完成 | 已完成 `POST /feedback`、`request_id` 贯穿、`scripts/badcase.py`；前端按钮未做（等最小页面） | 10h | ✅ 反馈可落 JSONL 并导出 Markdown；⏳ 前端入口待 P2-3 |
| P0-6 | v1 | 评测集扩到 100 条 ✅ | 已完成 94 正 + 6 负；新增 `expected_source` 与 file-hit / file-MRR 双指标；`eval/validate_dataset.py` 做数据校验 | 10h | ✅ 100 条 < 1 分钟跑完（不含模型首次加载）；报告含双指标 |
| P0-7 | v1 | 拒答与引用（最小可信度） | 阈值校准（数据不支持默认开启，保持关闭）、提示词引用约束、前端“已引用 / 检索未命中”徽标；报告见 `eval/threshold_report.md` | 8h | ✅ 校准报告、引用徽标与“模型内置知识·未联网”标注完成；⏳ 更可靠的拒答待 rerank / LLM-as-Judge |
| P0-8 | v1（2026-12 新增） | 垂直场景样板 ✅ | 新增运维工单知识库：模拟语料、结构化过滤、PII 脱敏、注入防护、demo/offline 双 profile、前端证据面板、独立评测 | 18h | ✅ 45 片段 / 12+3 评测；页面 Top-1 75%，过滤合规 100%，PII 残留 0；默认仍保持 FastAPI 场景 |

**顺序**：P0-1 → P0-2 → P0-6 → P0-7 → P0-5 →（M4）P0-3 → P0-4。
先能访问，再能流式，再做度量与可信度，最后补反馈；混合检索/rerank 等有度量后再做。

---

## 三、P1：让项目"讲得出深度"（约 40h）

| ID | 版本 | 改造项 | 具体内容 | 工时 | 验收标准 |
|---|---|---|---|---|---|
| P1-1 | v2 | 可观测 | 日志统一 `request_id`、检索耗时、token、命中片段 ID；手机号/邮箱脱敏；按大小轮转；可选接 Langfuse 做单请求 trace | 12h | ✅ `request_id` 与 `/metrics` 最小版已通；⏳ 脱敏 / 轮转 / Langfuse 待做 |
| P1-2 | v2 | 多知识库与版本 | `get_collection(name)` 参数化；写 `kb_id`/`kb_version`/`source_file`/`section` metadata；建库与增量统一走 `app/services/ingest.py`，内容哈希去重 | 14h | 同一文档重复入库不增加片段；可按 kb_id 过滤 |
| P1-3 | v2 | MCP 工具封装 | 把检索与知识库管理封装成 MCP Server（stdio），用 Cursor/Claude 验证调用；工具注册表化，新增工具只加一行 | 14h | 外部客户端可调用检索工具；注册表可扩展 |

> P1 的每一项都对应一个面试话题：可观测 → 排障方法；多知识库 → 数据建模；MCP → 协议理解。

---

## 四、P2：明确暂不投入（与目标冲突）

| 项 | 为什么不做 |
|---|---|
| 多租户 / 计费 / 配额体系 | 只有一个公网服务，多租户是过度设计，且与"只做远程轻量服务"冲突 |
| License / 授权 / 私有化安装包 | 属于商业交付，与"只做远程、不做驻场"冲突 |
| 复杂前端（Vue 重写） | 界面不是差异化，Gradio/极简页面够用 |
| 离线镜像导出、国产化适配 | 已有工作经验可讲，无需在个人项目重复投入 |
| 大规模压测 / K8s | 个人项目规模不需要，面试也问不到这么深 |

> 判断标准很简单：**这项改造能不能变成一篇文章或一段面试讲解？** 不能，就砍掉。

---

## 五、目标目录结构

```
rag-agent/
├── app/                        # 新增：服务化主体
│   ├── main.py                 # FastAPI 入口（SSE）
│   ├── api/routes.py           # /chat /health /metrics
│   ├── core/
│   │   ├── config.py           # pydantic-settings 统一配置
│   │   ├── limits.py           # 邀请码 + IP 限流 + 日 token 预算
│   │   └── logging.py          # request_id + 脱敏
│   ├── services/
│   │   ├── agent.py            # build_agent()
│   │   ├── ingest.py           # 统一切分（合并两套 chunk_text）
│   │   └── feedback.py         # 坏 Case 采集与导出
│   └── retrieval/
│       ├── hybrid.py           # BM25 + 向量 + RRF
│       └── rerank.py           # bge-reranker
├── eval/
│   ├── datasets/*.yaml         # 100 条评测集（分层）
│   └── report.py               # HTML 报告
├── ops/                        # 公网部署
│   ├── docker-compose.prod.yml
│   ├── Caddyfile               # 自动 HTTPS
│   └── cost.md                 # 成本测算与限额说明
├── scripts/
│   ├── badcase.py              # 坏 Case 导出
│   └── weekly_report.py        # 周报生成
├── retriever_pure.py           # 保留：建库 CLI（改为调用 services/ingest）
├── agent_react.py              # 保留：本地演示入口（改为薄封装）
└── agent_langgraph.py          # 保留：原理对照实现
```

**兼容策略**：三个原有入口（`agent_react.py` / `agent_langgraph.py` / `dashboard.py`）保持可运行，只把内部实现改为调用 `app/`。

---

## 六、工时与排期

| 阶段 | 时间 | 内容 | 工时 | 对应版本 |
|---|---|---|---|---|
| S1 | 2026.12–2027.01 | P0-1 公网化 + JD 调研 | 20h | v1 |
| S2 | 2027.02–03 | P0-2 ~ P0-4、P0-6 服务化与效果增强 | 50h | v1 |
| S3 | 2027.04–05 | P0-5 反馈闭环 + P1-1 可观测 + P1-2 多知识库 | 36h | v2 |
| S4 | 2027.06 | P1-3 MCP 工具封装 | 14h | v2 |
| 合计 | | | **120h** | |

> 按每周 12h 计，约 10 周纯开发量，摊到 8 个月执行，留出返工与写文章的时间。
> 合计 120h 不含合规与备案（约 8h，见 `06-compliance.md`），也不含写文章与求职动作。

---

## 七、改造时的三个坑

1. **模块级副作用**：`agent_react.py` 导入即校验 API Key、连库。抽 `build_agent()` 时全部改成惰性初始化，否则 FastAPI 启动与测试都会被卡住。
2. **切分逻辑两套**：`ingest_new_doc.py` 与 `retriever_pure.py` 各有一份 `chunk_text`，参数不同。先合并到 `app/services/ingest.py`，再谈增量入库。
3. **embedding 必须同源**：`embedding_utils.py` 注释已警告——建库/查询/评测必须同一模型。把"模型名 + 维度 + kb_version"写进 collection metadata，换模型必须重建库，不要在旧库上换模型。

---

## 八、公网化的额外注意

- **备案**：国内服务器需 ICP 备案，周期 1–3 周，S1 就要启动，否则上线时间整体后移。
- **密钥**：LLM Key 只放服务端环境变量，绝不下发到前端；仓库里不出现任何 key。
- **滥用**：公开地址会被人扫到，必须邀请码 + IP 限流 + 日预算三重限制，否则一晚就能刷掉几十元。
- **数据**：公开服务只放公开语料，禁止上传任何单位文档；日志不记录完整问题原文以外的个人信息。
