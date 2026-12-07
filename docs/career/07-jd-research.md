# 07 · 目标岗位 JD 调研（20 份 + 词频校准）

> **用途**：校准 02 的六层顺序。02 的原则是"顺序以 JD 词频为准"（02 §一、§六），本文就是那个"为准"的依据。
> **统计口径**：一个关键词只要出现在该 JD 的职责/要求正文（含"优先"项）即计 1 次，同一份 JD 不重复计。
> **样本**：成都 8 / 武汉 5 / 西安 5 / 远程 2 = 20 份。筛选词：AI 应用开发 / LLM 应用 / 大模型应用 / RAG / Agent。

---

## 一、20 份 JD 明细

| 序号 | 公司 | 岗位 | 城市 | 经验 | 薪资 | 硬性要求（3 条） | 关键词 |
|---|---|---|---|---|---|---|---|
| 1 | 四川具身人形机器人 | Agent 大模型应用工程师（机器人场景） | 成都·高新区 | 3–5 年 | 20–40k·13薪 | ① 硕士，机器人/多模态场景 SFT + DPO/RLHF 微调与分布式训练<br>② 建评测体系（指令遵循率/幻觉率/任务成功率/时延）<br>③ Agent 落地：Function Calling + LangGraph/Dify 工作流 + RAG + 记忆机制 | 微调DPO / 评测体系 / LangGraph / RAG / FunctionCalling / 多模态 |
| 2 | 零食有鸣 | AI Agent 开发工程师 | 成都 | 1–3 年 | 未披露 | ① 企业级 RAG 全链路：清洗→Chunking→Embedding→Hybrid Search→Rerank→缓存<br>② LangGraph/LangChain/LlamaIndex 搭 Agent 工作流（规划/工具/多轮）<br>③ Java 或 Python + MySQL/Redis/Spark 工程底座 | Chunking / HybridSearch / Rerank / LangGraph / Redis缓存 / 多轮 |
| 3 | 成都九号诶艾科技 | 高级 AI 开发工程师（知识体系 Agent 标品） | 成都 | 3–5 年 | 未披露 | ① RAG 系统设计：数据库/文档/图片等异构数据的知识召回<br>② 多 Agent 系统的抽象与开发<br>③ 对 AI 产出内容做评估、优化与迭代 | RAG / 多Agent / 异构数据 / 内容评估 |
| 4 | 四川华体照明科技 | 算法工程师（大模型） | 成都 | 2 年以上 | 20–30k | ① 硕士 + 2 年 NLP/大模型，至少完整参与 1 个 AI 应用上线<br>② LangChain/LlamaIndex/vLLM + PyTorch/Transformer<br>③ 云原生（K8s/Docker）+ 高并发（异步IO/gRPC/WebSocket）+ MLOps | vLLM / K8s / 高并发 / MLOps / LangChain |
| 5 | 成都知心话唠科技 | 大模型后端开发工程师（AIGC） | 成都·双流 | 未标注 | 15–20k | ① Python 后端架构设计、编码与上线部署<br>② Prompt + 微调 + RAG/Agent 架构落地<br>③ 跟踪 LangChain/AutoGen/LlamaIndex 并引入产品 | Python后端 / Prompt / 微调 / RAG / Agent |
| 6 | 四川空间座标信息科技 | AI 应用开发工程师 | 成都·武侯 | 不限 | 10k 起 | ① LangChain/LlamaIndex 打造 Agent 与 RAG 系统<br>② 调研业务场景，输出 AI 工具路线与自动化脚本<br>③ 内部 AI 工具（对话平台/提示词库/API 服务）维护与后端支撑 | LangChain / RAG / Agent / 提示词库 / API服务 |
| 7 | 成都雷电微力科技 | 软件工程师（大模型工程化） | 成都·双流 | 2 年以上 | 10–20k | ① 本地化部署 Llama/Qwen/DeepSeek，做 Prompt + 微调 + RAG 工程化<br>② 知识库建设：手册/生产日志/检测标准向量化<br>③ Vue3 后台 + Python/Java/Node 后端，集成 MES/ERP | 本地部署 / RAG / 向量化 / 微调 / MES集成 |
| 8 | 某 AI 初创（20 人，成都高新区） | 大模型应用开发工程师 | 成都·高新区 | 不限 | 15–25k | ① 熟练 Python，会用至少一种主流大模型 API<br>② RAG 流程搭建 + 提示词设计 + 应用端功能迭代<br>③ 接触过向量数据库与 LangChain；有知识库问答/智能客服项目优先 | Python / API调用 / Prompt / RAG / 向量库 |
| 9 | 小米科技 | 高级 AI 系统开发工程师（大模型与 RAG 方向） | 武汉 | 经验不限 | 25–30k | ① RAG 四层架构（存储/检索/推理/缓存）选型，Milvus/ES 向量库<br>② Agent 工作流编排 + MCP 工具调用 + 任务规划<br>③ 高可用低延迟分布式推理服务（Java/Go/Python），量化与动态批处理 | RAG架构 / Milvus / ES / MCP / 分布式推理 / 高并发 |
| 10 | 考比锐特（武汉）数智科技 | 全栈 AI 应用工程师 | 武汉·汉阳 | 1–3 年 | 10–20k | ① LLM API + 向量库 + 知识库 + Agent 框架集成，会 Function Calling/Tool Use/MCP<br>② 私有知识库 RAG：解析/向量化/多模态检索/幻觉控制<br>③ 前后端全流程开发并部署上线 | FunctionCalling / MCP / RAG / 多模态 / 全栈 |
| 11 | 格瑞拓动力 | AI 应用工程师（Agent/RAG） | 武汉·江夏 | 经验不限 | 10–20k | ① 熟练主流 Agent 框架且精通 RAG，有知识库/向量库检索优化经验<br>② 提示工程、工具调用、记忆管理<br>③ 能量化 Agent 落地收益（效率/成本/错误率） | RAG / Agent框架 / 工具调用 / 记忆管理 / 收益量化 |
| 12 | 某制造业数字化企业 | AI 应用工程师 | 武汉·东湖高新 | 3 年以上 | 12–22k·13薪 | ① LLM 私有化落地：知识库 RAG/智能问答/文档解析/Agent 流程编排<br>② 对接向量库与 LLM 服务，做 Prompt 与检索策略优化<br>③ 与数据治理团队协同，把 AI 嵌入 ERP/PLM | RAG / Agent编排 / 文档解析 / Prompt / 私有化部署 |
| 13 | 北京软通动力云计 | 全栈 AI 应用工程师 | 武汉 | 5–10 年 | 未披露 | ① Agent 架构：Planning/ToolUse/Memory/Execution，ReAct/CoT/ToT<br>② RAG：切片、向量检索、重排序策略优化<br>③ 工具层与多模态集成，负责服务治理与成本控制 | ReAct / CoT / Agent架构 / Rerank / 多模态 / 成本控制 |
| 14 | 北京万维盈创 | 大模型算法工程师（西安） | 西安·长安 | 3 年以上 | 16–22k·13薪 | ① 3 年以上 AI/NLP，有 DeepSeek/Qwen 微调与部署经验<br>② LangChain/LlamaIndex + Agent 任务规划与多步执行<br>③ 领域知识库：知识抽取、结构化、向量化存储 | 微调 / LangChain / Agent / 向量化 / RAG / CoT |
| 15 | 无锡雪浪数制科技 | 大模型算法工程师 | 西安·高新区 | 3–5 年 | 20–28k | ① RAG 与 AI Agent Workflow 架构、大模型推理方向<br>② Python 动手搭应用，Prompt + LangChain/LangGraph<br>③ 国产 CPU/GPU 适配与一体机/集群部署 | RAG / AgentWorkflow / LangGraph / 国产化适配 / 部署 |
| 16 | 西安翔腾微电子科技 | 智能算法工程师 | 西安·碑林 | 3–5 年 | 12–24k·15薪 | ① Python/C++，掌握 Qwen/Llama/GLM 的部署、微调、推理原理<br>② vLLM/Ollama 等部署推理框架<br>③ RAG/Agent/领域微调至少一项，能落地知识库与智能问答 | vLLM / Ollama / 微调 / RAG / Agent |
| 17 | 徕铂科服（上海）信息科技 | 算法工程师（Agent/对话平台） | 西安 | 3 年以上 | 15–30k | ① 3 年以上 AI Agent 训练与微调，有对话类产品经验优先<br>② RAG 实战 + LangChain/LangGraph 独立设计 Agent 工作流<br>③ 精通 Milvus 等向量库 | Agent工作流 / LangGraph / RAG / Milvus / 微调 |
| 18 | 某教育科技企业 | AI 算法工程师 | 西安·雁塔 | 3 年以上 | 14–18k | ① LLM + NLP 文本解析结构化，含清洗/去重/脱敏/Token 优化<br>② LangChain/AutoGen 做智能体开发与任务编排<br>③ Prompt + CoT + 轻量 RAG 治幻觉；SFT/LoRA 小规模微调 | LangChain / AutoGen / CoT / RAG / LoRA / Token成本 |
| 19 | 成都创元聚星科技 | 高级 AI 应用开发/架构师（远程） | 远程 | 3–5 年 | 未披露 | ① Agent 架构：RAG/Tool Calling/Workflow/Memory/Multi-Agent<br>② 从原型到线上交付闭环，含服务治理、效果评估、性能与成本控制<br>③ 跟进 Cursor/Claude Code/OpenHands 等 AI Coding 落地 | MultiAgent / ToolCalling / Memory / 服务治理 / 成本控制 |
| 20 | Superbo | AI Engineer（mid/senior，RAG & Agentic） | 远程 | 3–5 年+ | 未披露 | ① Python + FastAPI/Sanic 后端，LLM 集成与 Prompt Engineering<br>② LangGraph/LangChain + MCP server + REST API Gateway<br>③ RAG + Text-to-SQL + PII 脱敏 + prompt 注入防护 | FastAPI / LangGraph / MCP / RAG / Text2SQL / 注入防护 |

---

## 二、词频表（按出现次数降序）

| 关键词 | 出现次数 | 我是否具备 | 对应 02 的哪层 |
|---|---|---|---|
| RAG / 检索增强 | 20 | 是 | L1 |
| Agent / 工具调用（FC、MCP、Tool Use） | 18 | 是 | L5 |
| LangChain / LangGraph / LlamaIndex | 11 | 是 | L5 |
| 服务化 / 高并发 / 服务治理 | 10 | **否** | L3 |
| 向量库 / 向量化（Chroma、Milvus、pgvector、ES） | 9 | 是 | L4 |
| 部署 / 推理优化（vLLM、Ollama、量化、K8s、私有化） | 9 | 部分 | L4 |
| 行业业务域落地（制造、教育、机器人、零售） | 8 | 部分 | L6 |
| 评测 / 效果优化 | 7 | 部分 | L2 |
| 微调 / SFT / LoRA / DPO | 7 | **否** | 02 §四 明确不学 |
| 记忆管理 / 多轮对话 | 4 | 部分 | L5 |
| 多模态 | 3 | 否 | — |
| 文档解析 / Chunking / 切分 | 3 | 部分 | L1 |
| Text-to-SQL / 结构化输出 | 1 | 否 | L5 |
| 安全 / 注入防护 / PII | 1 | 否 | L5 |

**"是 / 部分 / 否" 的判定依据**（按仓库现状）：

- `chromadb` + `langgraph` + `embedding_utils.py` + `retriever_pure.py` → RAG、向量库、LangChain/LangGraph 判"是"
- `agent_langgraph.py` 有 `StateGraph` + `MemorySaver` + ToolNode → Agent 判"是"，但记忆是内存版 → 记忆管理判"部分"
- `evaluate_retrieval.py` 只有 Hit@k/Recall/MRR，无 RAGAS、无 LLM-as-Judge、无端到端 → 评测判"部分"
- 交付面是 `gradio`（`dashboard.py`），无 FastAPI/SSE/限流/公网 → 服务化判"**否**"
- 有 `Dockerfile` + `docker-compose.yml` + 麒麟离线经验，但无 vLLM/Ollama/量化实测 → 部署判"部分"
- 无 SFT/LoRA/DPO 代码、无微调数据管线 → 微调判"**否**"

---

## 三、验收结论

按 `04-execution-plan.md` M1 的规则跑一遍：

| 判据 | 实测 | 是否触发 |
|---|---|---|
| Top10 里"否" ≥ 3 项 → 调整 02 顺序 | 否 = 2 项（服务化、微调） | **未触发** |
| Top10 里"是" ≥ 7 项 → 方向没问题，按原计划走 | 是 = 4 项（RAG、Agent、LangChain、向量库） | **未触发** |

两条硬判据都没踩线，所以**不能直接说"方向没问题"**——真实状态是"4 是 + 4 部分 + 2 否"，卡在中间。但 02 §一 自己留了第二条判据，这条踩线了：

> "如果 JD 里'高并发服务化'出现得比'rerank'多，就先做 L3 再做 L1。"

- 服务化 / 高并发：**10 次**
- Rerank / 重排序：**3 次**（序号 2、13，及 9 的"检索层选型"）

**→ 结论：L3 服务化提前到 L1 之前执行**，02 的 L1→L2→L3 顺序调整为 **L3 → L1 → L2 → L5**。理由：10/20 的岗位把"能上线、能扛、能算成本"写进硬性要求，而 LLM 应用岗面试的第一道筛是"你有没有跑在公网上的东西"，不是"你 Hit@1 多少"。检索做得再好，没有可访问地址，连被追问的机会都没有。

配套两个动作：

1. **补"部分"的 4 项**，优先 `部署/推理优化`（9 次，只差 vLLM/量化一组实测数据）和 `评测`（7 次，只差 RAGAS + 100 条集）。
2. **微调（7 次）不投入 3 周实做**：20 份里它几乎全是"有微调经验优先"的软条件，无一份把它列为一票否决；02 §四 的"不学训练"结论仍成立，面到就答"用 LoRA 在 x 场景做过小规模 SFT，收益不如 RAG，所以主攻检索"——这是解释成本，不是学习成本。

---

## 三点五、2026-12 新增能力对 JD 的覆盖

| JD 关键词 | 出现次数 | 新增证据 |
|---|---:|---|
| 文档解析 / Chunking | 3 | `scripts/build_ops_kb.py` 解析 Markdown / JSONL / CSV，统一 metadata |
| 向量库 / 结构化过滤 | 9 | `FilterSet` + Chroma `where` 下推 + BM25 二次过滤 |
| 私有化 / 离线适配 | 9 | `demo` / `offline` 双 Profile、本地 OpenAI 兼容端点、无外网启动说明 |
| 安全 / 注入防护 / PII | 1 | `app/security/` 四层脱敏与证据包裹，评测报告 PII 残留 0 |
| 评测 / 效果优化 | 7 | `eval/eval_ops.py` 独立垂直评测，不覆盖历史基线 |
| 行业业务域落地 | 8 | 运维工单/SOP/故障手册场景，模拟航天/石油/政府类受限环境的工程约束 |

> 这些不是“接了真实政企项目”的证据，而是“能讲清垂直场景技术约束”的证据；定位仍是跳槽资产，不是商业交付。

---

## 四、数据来源与局限（必须知道的部分）

- **抓取方式**：BOSS 直聘、猎聘、拉勾都要登录且反爬，**没有登录态抓不到**。本文 20 条来自公开检索快照，原始来源分布：BOSS 直聘 / 猎聘 7 条（序号 1、2、3、7、11、13、19）+ BOSS 转载页 1 条（8）；企查查 4 条（14、15、16、17）；全职招聘网 2 条（12、18）；人才网 3 条（4、9、5）；智联 1 条（10）；校招平台 1 条（6）；公司官网 1 条（20）。
- **牛客与拉勾**：只命中 1 条西安算法岗（面议、偏运筹优化，非大模型应用方向），未收录。这两个渠道要用真实账号登录后再补。
- **薪资口径**：均为招聘方标注的月薪区间，万→k 已统一；`·13薪` 为标注的年薪月数。**5 条标注"未披露"**（序号 2、3、13、19、20）——BOSS 上大量岗位薪资需登录才可见，未臆造。
- **公司名**：序号 8、12、18 的招聘方未在公开页披露全称，按规模/行业描述。
- **发布日期**：集中在 2025-08 至 2026-11。已剔除明确标"已结束"的岗位（如西安高新区 13–23k 那条）。
- **复核方式**：登录后按上表"公司 + 岗位"逐条搜回原链接，删掉已关闭的，再从拉勾/牛客各补 2–3 条替换，样本就干净了。词频结论不会因 2–3 条替换而翻转（服务化 10 vs rerank 3 的差距足够大）。
