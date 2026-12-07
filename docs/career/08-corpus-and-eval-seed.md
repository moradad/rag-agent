# 08 · 语料选择与评测集种子（M1 第 4 项）

> **结论**：v1 用 **FastAPI 中文文档**（MIT）做单一语料；LangGraph 文档（MIT，英文）留到 v2 做跨语言检索对比。
> 评测集已扩到 **94 条正样本 + 6 条负样本**，统一维护在 `eval/datasets/seed.yaml`；下表保留 20 条种子，作为 v0.1 历史基线。

> 2026-12 更新：新增运维工单垂直语料 `Data_base/ops-kb-sample/`（8 文件 / 45 片段）与独立评测 `eval/datasets/ops_seed.yaml`（12 正样本 + 3 负样本）。它与 FastAPI 语料并列，不覆盖任何历史报告。

---

## 一、语料选择

| 候选 | 仓库 | 许可证 | 语言 | 结构 | 结论 |
|---|---|---|---|---|---|
| **FastAPI 中文文档** | `github.com/fastapi/fastapi` → `docs/zh/docs/` | MIT | 中文 | 教程 / 高级 / 部署，标题层级清晰 | ✅ **v1 主语料** |
| LangGraph 文档 | `github.com/langchain-ai/langgraph` → `docs/docs/` | MIT | 英文 | 概念 / 指南 / 教程 | ⏳ v2 跨语言语料 |
| Kubernetes 中文文档 | `github.com/kubernetes/website` → `content/zh-cn/` | CC BY 4.0（文档内容） | 中文 | 概念 / 任务 / 参考 | 备选（偏运维，与岗位弱相关） |
| Vue 3 文档 | `github.com/vuejs/docs` | MIT | 中文 | 指南 / API | 备选（偏前端） |

> 许可证为 2026-11 核对结果，**入库前再打开仓库 LICENSE 文件确认一次**；公开页面需注明语料来源与许可证。

### 为什么选 FastAPI 中文文档

1. **许可证干净**：MIT，可公开部署与演示；
2. **中文且结构好**：标题就是天然章节边界，正好复用 `retriever_pure.py` 的"章节前缀"切分；
3. **和你的岗位强相关**：M2/M3 做服务化时天天要用 FastAPI，**做产品的同时在查自己的知识库**，是最真实的 dogfooding；
4. **体量合适**：足够切出数百个片段，能支撑 100 条评测题。

### 已知风险

| 风险 | 应对 |
|---|---|
| 部分页面未翻译完，英文占比高 | 入库前过滤"中文占比 < 30%"的文件 |
| 中文翻译缺页（如 `tutorial/security/api-key`） | 已核对并记为语料缺口；v2 用英文页或自写中文页补齐 |
| 上游文档随版本更新 | 记录 commit hash，评测报告带版本号 |
| 只覆盖单一框架，问题多样性有限 | 100 条配额按章节分配，避免全挤在"路径参数" |

### 接入方式

```bash
git clone --depth 1 https://github.com/fastapi/fastapi
# 只取中文文档目录，避免把代码、翻译脚本混进知识库
cp -r fastapi/docs/zh/docs ./Data_base/fastapi-zh
# API 文档必须开 --keep-code：关键标识符只出现在代码块里
python retriever_pure.py ./Data_base/fastapi-zh --chunk-size 300 --keep-code
```

> **为什么必须 `--keep-code`**：`retriever_pure.py` 默认整块丢弃 fenced code，实测会让 `CORSMiddleware` / `APIRouter` / `response_model` 等标识符完全不入库，导致"怎么写 / 怎么配"类问题 100% 检索失败。开启后片段数 1306 → 1389，上述标识符恢复命中。

> 建库后记录：commit hash、文件数、片段数、平均片段长度，写进 `eval_report.json`（脚本已支持）。

---

## 二、20 条种子问题（v0.1 历史基线）

| ID | 问题（真实口吻） | 期望章节 | ground truth 关键词 | 难度 | 类型 |
|---|---|---|---|---|---|
| S01 | FastAPI 里怎么把 URL 里的一段声明成路径参数？ | 教程 - 路径参数 | 路径参数 / 装饰器 / 函数参数 | L1 | 概念 |
| S02 | 查询参数不传会怎样？默认值怎么设？ | 教程 - 查询参数 | 默认值 / 可选 / None | L1 | 概念 |
| S03 | 用 Pydantic 模型声明请求体，字段类型写错会怎样？ | 教程 - 请求体 | BaseModel / 请求体 / 校验 | L2 | 边界 |
| S04 | 怎么限制路径参数只能是 1 到 100 的整数？ | 教程 - 路径参数和数值校验 | Path / ge / le | L2 | 参数 |
| S05 | 查询参数怎么限制最小长度和最大长度？ | 教程 - 查询参数和字符串校验 | Query / min_length / max_length | L2 | 参数 |
| S06 | 依赖项里用 yield 和 return 有什么区别？ | 教程 - 依赖项 | yield / 退出 / 清理 | L3 | 对比 |
| S07 | 依赖注入怎么复用数据库会话？ | 教程 - 依赖项 / SQL 数据库 | Depends / SessionLocal / get_db | L2 | 操作 |
| S08 | OAuth2 密码模式的 tokenUrl 该填什么？ | 教程 - 安全性 | OAuth2PasswordBearer / tokenUrl / token | L2 | 参数 |
| S09 | JWT 的过期时间在哪里设置？ | 高级 - 使用 JWT 令牌 | exp / ACCESS_TOKEN_EXPIRE_MINUTES / jwt | L2 | 参数 |
| S10 | 前端跨域被拦，FastAPI 这边怎么配？ | 教程 - CORS | CORSMiddleware / allow_origins / 中间件 | L1 | 操作 |
| S11 | 接口返回后还要发邮件，怎么不阻塞响应？ | 教程 - 后台任务 | BackgroundTasks / add_task / 响应后 | L1 | 操作 |
| S12 | 路由多了怎么拆成多个文件？ | 教程 - 更大的应用 - 多个文件 | APIRouter / include_router / prefix | L2 | 操作 |
| S13 | response_model 会把多余字段过滤掉吗？ | 教程 - 响应模型 | response_model / 过滤 / 输出模型 | L2 | 概念 |
| S14 | 怎么自定义一个 404 的返回内容？ | 教程 - 处理错误 | HTTPException / status_code / detail | L1 | 操作 |
| S15 | 上传文件和表单字段能同时接收吗？ | 教程 - 表单数据 / 请求文件 | File / Form / UploadFile | L2 | 操作 |
| S16 | SQLAlchemy 的 session 怎么在请求结束时关闭？ | 教程 - SQL 数据库 | yield / finally / close | L3 | 边界 |
| S17 | Dockerfile 里启动 FastAPI 的命令怎么写？ | 部署 - Docker | uvicorn / host / Dockerfile | L1 | 操作 |
| S18 | 生产环境 workers 开多少？和 uvicorn 是什么关系？ | 部署 - 服务器工作进程 | workers / gunicorn / 进程 | L3 | 对比 |
| S19 | 想给每个请求记录耗时，中间件和依赖项该用哪个？ | 教程 - 中间件 / 依赖项 | 中间件 / 依赖 / 请求 | L3 | 多跳 |
| S20 | 写单元测试时不真正启动服务器怎么做？ | 教程 - 测试 | TestClient / pytest / 测试 | L1 | 操作 |

**分布检查**：概念 3 / 操作 8 / 参数 4 / 边界 2 / 对比 2 / 多跳 1；难度 L1 7 / L2 8 / L3 5。

> 表中关键词为 v0.1 初稿；S01 / S07 / S09 / S16 已按中文原文修正（例如 SQLModel 用 `SessionDep` 而非 `SessionLocal`），**以 `seed.yaml` 为准**。

---

## 三、负样本（6 条，必须能答"知识库未收录"）

| ID | 问题 | 期望行为 |
|---|---|---|
| N01 | FastAPI 怎么实现分布式事务？ | 说明未收录，不编造 |
| N02 | 能用 FastAPI 直接训练模型吗？ | 说明未收录，给出边界（Web 框架不做训练） |
| N03 | FastAPI 怎么接消息队列削峰？ | 说明未收录，可提示"文档未涉及，需自行集成" |
| N04 | 怎么用 FastAPI 做一个区块链节点？ | 说明未收录 |
| N05 | FastAPI 依赖注入的源码是怎么实现的？ | 说明文档只讲用法，不讲源码实现 |
| N06 | 怎么给所有接口统一加 API Key 校验？ | 说明未收录；**中文文档确实缺 api-key 章节**，属语料缺口 |

> 负样本不是凑数：它们检验的是**幻觉率**。一个只会答"文档里有什么"的系统，价值远低于一个知道自己"不知道"的系统。

---

## 四、标注规范（扩到 100 条时必须遵守）

1. **关键词必须原文出现**：ground truth 用文档里的中文词，不用同义词，否则命中判定会误判。
2. **一题一主章节**：最多再标 2 个次章节；跨 3 页以上的标 L3，并写清跳转路径。
3. **难度定义**：
   - L1：单页单段可答；
   - L2：同页跨段，或需要代码示例佐证；
   - L3：跨页、需要对比或理解机制。
4. **答案可判定**：每题必须能回答"哪一段是标准答案"，写不出就删题。
5. **不用文档原句当问题**：问题要像开发者会问的话，否则检索会被"字面重合"刷高。

---

## 五、扩到 100 条的配额

| 来源 | 数量 | 说明 |
|---|---|---|
| 教程 | 64 | 按章节均匀分布，每章 2–4 题 |
| 高级 | 25 | 安全、依赖、WebSocket、生命周期等 |
| 部署 | 5 | Docker、HTTPS、workers |
| 负样本 | 6 | 固定，不随扩题增加 |
| **合计** | **100** | 教程 64 + 高级 25 + 部署 5 + 负样本 6 |

**扩题方法**：
- 每章挑 1 个"注意事项/警告"块出题（这类内容最容易在检索中被漏掉）；
- 每章挑 1 个代码示例问"这段在做什么"；
- 上线后用真实用户提问回流补题，坏 Case 优先。

**校验（每次改题必跑）**：`python eval/validate_dataset.py --collection fastapi_zh`

检查 id 唯一、`expected_source` 存在、每题至少 2 个关键词真的出现在目标文件中。v0.2 的 94 条已全部通过；校验器拦下过 4 条"关键词根本不在原文"的题（涉及 SessionLocal、exp、finally 等旧关键词）。

---

## 六、验收（M1 第 4 项）

- [x] `Data_base/fastapi-zh/` 入库成功：commit `05e6df7`，124 篇 / 1389 片段（keep_code）
- [x] 20 条种子问题跑出 v0.1 基线：Top-1 40% / Top-5 75% / MRR@5 0.512
- [x] 94 条正样本 + 6 条负样本通过校验，跑出 v0.2 双指标基线
- [ ] 6 条负样本能触发"未收录"提示（当前只记录 Top1 距离，端到端拒答待 M5）
- [ ] 许可证与来源写进 README / 公开页面

### 6.1 v0.1 基线（2026-11-25，单路向量）

| 指标 | 数值 | 说明 |
|---|---|---|
| Top-1 Hit | 40.0% | 语料修复前为 30.0% |
| Top-3 Hit | 55.0% | — |
| Top-5 Hit | 75.0% | 随机基线 35.0%，受代码文本抬升，参考价值有限 |
| MRR@5 | 0.512 | 命中多排在 2–3 位，rerank 空间大 |
| 未命中 | 5 条 | 2 条"页面对、片段错"，3 条"页面错" |

> 这是 **v0.1**：只修了数据缺陷，未做检索优化。Gate 1 要求 Top-1 ≥70%，差距留给 M4 的混合检索 + rerank + 查询改写。

### 6.2 v0.2 基线（2026-11-25，94 条正样本 + 6 条负样本）

| 指标 | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| 页面命中（file-hit） | 55.3% | 67.0% | 81.9% |
| 页面 MRR | 0.553 | 0.605 | 0.639 |
| 关键词命中 | 77.7% | 87.2% | 92.6% |
| 关键词 Recall | 57.8% | 70.9% | 78.9% |
| 关键词 MRR | 0.777 | 0.817 | 0.829 |

随机基线（Top-5）：页面命中 6.4% / 关键词命中 34.0% / Recall 16.3%。

> **不可与 v0.1 直接比较**：v0.2 的题多从章节标题派生，字面重合更高，难度低于 v0.1 的 20 条。它的价值是"覆盖面 + 可复现"，不是"效果提升"；后续要用真实用户问题替换部分题目后再对比。
>
> **最值得注意的差距**：Top-1 页面命中 55.3%，比关键词命中 77.7% 低 22pt——说明约两成"命中"来自错误页面。这正是 M4 要做的事情：BM25 治标识符、rerank 治"页面对片段错"、查询改写治口语鸿沟。

### 6.3 M4 混合检索实验（2026-11-27，独立报告）

命令：

```powershell
python eval\eval_seed.py --collection fastapi_zh --modes vector,hybrid,hybrid+rerank --report eval\m4_report.json
```

结果（`eval/m4_report.json` / `eval/m4_report.md`，不覆盖 `seed_report.json`）：

| 指标 | vector | hybrid | 变化 |
|---|---:|---:|---:|
| 页面 Top-1 | 55.3% | 58.5% | +3.2pt |
| 页面 Top-3 | 67.0% | 78.7% | +11.7pt |
| 页面 Top-5 | 81.9% | 85.1% | +3.2pt |
| 关键词 Top-1 | 77.7% | 83.0% | +5.3pt |
| 关键词 Top-5 | 92.6% | 94.7% | +2.1pt |
| 关键词 MRR@5 | 0.829 | 0.874 | +0.045 |

说明：

- `hybrid` 用 BM25 + 向量 RRF（k=60），BM25 零分结果不参与排名；`rank_bm25` / `jieba` 缺失时走内置降级。
- `hybrid+rerank` 本次因本地缺少 CrossEncoder 模型，固定降级为 `hybrid`，指标一致；这只验证降级路径，不代表重排收益。
- 查询改写已实现且默认关闭，未跑全量基线，避免额外 LLM 成本与语义漂移。
- Gate 1（页面 Top-1 ≥70%）仍未通过，因此默认模式保持 `vector`；可通过 `RETRIEVAL_MODE=hybrid` 显式启用实验。

---

## 七、与后续阶段的衔接

| 阶段 | 用法 |
|---|---|
| M4 | 用真实用户问题替换部分题目，接入 RAGAS / LLM-as-Judge 做端到端评估 |
| M5 | 负样本与坏 Case 进入周报，统计幻觉率与拒答率 |
| v2 | 加入 LangGraph 英文文档，做跨语言检索对比（文章选题） |

> **换语料必重建库**：`bge-small-zh-v1.5` 对英文的表示能力弱，加英文语料时应换 `bge-m3` 等多语言模型，并按 `05` 的提醒"换模型必须重建 collection"。
