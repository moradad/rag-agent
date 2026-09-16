# 生产化部署方案设计

> 本文档说明本项目**从单机 Demo 演进到生产级服务**的路径与设计取舍。
> 当前仓库已实现的能力标注为「✅ 已实现」，其余为方案设计（未在 Demo 中落地，避免过度工程）。

---

## 一、当前状态：单机 Demo

| 层 | 当前实现 | 特点 |
|---|---|---|
| 接入层 | Gradio 单进程 | 面向人工交互，非 API 服务 |
| 编排层 | LangGraph 在进程内运行 | 状态机 / ToolNode 均可用 |
| 向量库 | ChromaDB `PersistentClient`（本地文件） | 零运维，适合单机 |
| Embedding | 进程内加载 `bge-small-zh-v1.5` | 无需外部依赖，但每进程独占内存 |
| 会话记忆 | `MemorySaver`（内存） | 进程重启即丢失，无法多副本共享 |
| 可观测 | JSONL 日志 + Gradio 看板 | 有数据采集，无监控告警 |
| 安全 | 环境变量管理密钥 + HITL 护栏 ✅ | 危险操作需人工确认 |

**能力边界**：功能完整、逻辑正确、可演示；但无法水平扩展、无法多副本共享会话、并发与成本不可控。

---

## 二、生产架构演进

```mermaid
flowchart TB
    subgraph Client["接入层"]
        NG["Nginx / API Gateway<br/>鉴权 · 限流 · 路由"]
    end
    subgraph App["应用层（无状态，可水平扩展）"]
        API["FastAPI 服务<br/>/chat · /ingest · /health"]
        AG["LangGraph Agent<br/>容器多副本"]
    end
    subgraph Middle["中间件"]
        RD["Redis<br/>embedding 缓存 · 会话 checkpoint · 限流计数"]
        MQ["消息队列<br/>文档批量入库 · 异步任务"]
    end
    subgraph Data["数据与模型层"]
        VDB["向量库<br/>Milvus / pgvector"]
        EMB["Embedding 服务<br/>TEI / vLLM（GPU 复用）"]
        LLM["LLM 网关<br/>Key 托管 · 多模型路由 · 降级"]
    end
    subgraph Obs["可观测"]
        LOG["日志 ELK"]
        MON["监控 Prometheus + Grafana"]
        TRACE["LLM Trace Langfuse"]
    end
    NG --> API --> AG
    AG --> RD
    AG --> MQ
    AG --> VDB
    AG --> EMB
    AG --> LLM
    AG -.埋点.-> Obs
```

### 分层演进对照

| 层 | Demo | 生产方案 | 演进理由 |
|---|---|---|---|
| 接入 | Gradio | FastAPI + Nginx | 前后端分离，便于被其它系统调用、做鉴权限流 |
| 编排 | 单进程 | 容器 + K8s 多副本 | 应用层必须无状态才能水平扩展 |
| 向量库 | 本地 Chroma | Milvus / pgvector / ES | 需要持久化、副本、水平扩展与更强的过滤能力 |
| Embedding | 进程内模型 | 独立推理服务（TEI/vLLM） | **避免每个副本各加载一份模型**，GPU 复用，便于统一升级模型 |
| LLM | 直连 API | LLM 网关 | Key 集中在网关托管（不进业务容器）、多模型路由、限流与降级 |
| 缓存 | 无 | Redis | **相同问题的 embedding 与答案可复用，是成本优化的第一杠杆** |
| 异步 | 同步 | Kafka / RabbitMQ | 批量文档入库是长任务，应异步化避免阻塞请求 |
| 会话记忆 | `MemorySaver` | Redis / Postgres Checkpointer | 多副本必须共享会话状态，否则用户请求落到不同副本会「失忆」 |
| 可观测 | 日志文件 | ELK + Prometheus + Langfuse | 需要指标告警与单次请求的完整链路 trace |
| 安全 | 环境变量 + HITL ✅ | KMS/Vault + HITL | 密钥托管；危险操作人工确认（已在 Demo 实现） |

---

## 三、关键设计决策

### 1. 为什么 Embedding 必须独立服务化？
若每个应用副本都在进程内加载模型：N 个副本 = N 份内存占用与 N 份 GPU 显存，模型升级需全量重启。
拆成独立推理服务后，应用层变成无状态的轻量容器，模型服务可单独扩缩容与灰度升级。

### 2. 为什么要缓存？
LLM 调用是主要成本与延迟来源。检索类问答存在大量重复或近似重复请求，缓存 embedding 与最终答案能直接降低 token 消耗与 P95 延迟。缓存键需包含知识库版本号，避免知识库更新后返回脏数据。

### 3. 为什么会话记忆要外置？
`MemorySaver` 存在进程内存中，一旦多副本部署，同一用户的请求可能落到不同副本，上下文就会丢失。改为 Redis/Postgres Checkpointer 后，会话状态与计算实例解耦，这是水平扩展的前提。

### 4. 为什么危险操作要人工确认？（✅ 已实现）
LLM 生成的代码不可全信。本项目在代码执行工具前做风险模式扫描，命中文件删除/写入、系统命令、网络请求时通过 LangGraph `interrupt()` 暂停、等待人工确认后才继续，拒绝则无副作用中止。

---

## 四、成本控制手段

| 手段 | 说明 |
|---|---|
| 缓存命中 | embedding 缓存 + 答案缓存，直接减少重复计费 |
| 模型分级路由 | 简单问题走小模型，复杂问题才用大模型 |
| 批量 embedding | 文档入库时批量编码，提升 GPU 利用率 |
| 检索优先 | 知识库能回答的问题不调用 LLM 生成 |
| Token 计量 | 按会话/用户维度统计 token 消耗，定位异常调用 |

---

## 五、与岗位技术要求的对应

| 岗位要求 | 本项目对应 |
|---|---|
| 分布式系统 | 无状态应用层 + 外置会话存储 + 向量库独立部署 |
| 微服务架构 | Agent 服务 / Embedding 服务 / LLM 网关职责拆分 |
| 消息队列 | 文档批量入库异步化（Kafka/RabbitMQ） |
| 缓存 | Redis 缓存 embedding 与答案，成本与延迟双降 |
| 系统设计能力 | 本文档的分层演进与取舍分析 |
| AI 应用落地 | RAG + Agent 编排 + 质量评测 + 安全护栏（均已实现） |

---

## 六、本地容器化运行（已提供）

```bash
# 1. 准备环境变量
cp .env.example .env      # 填入 DEEPSEEK_API_KEY

# 2. 构建并启动（Agent + 看板）
docker compose up -d --build

# 3. 访问
#    Agent   http://localhost:7862
#    看板     http://localhost:7861

# 4. 停止
docker compose down        # 加 -v 会同时删除向量库数据卷
```

镜像特性：依赖分层缓存、构建期预下载 embedding 模型（运行时离线）、内置 `HEALTHCHECK`、向量库与日志通过 volume 持久化。
