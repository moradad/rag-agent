# demo / offline 双 Profile 对比

> 两种形态共用同一套 FastAPI、Agent、检索层和前端，只通过环境变量切换。

## 一、对比表

| 维度 | `demo` | `offline` |
|---|---|---|
| 目的 | 面试官远程快速验证 | 证明受限内网适配能力 |
| LLM | DeepSeek / 云端 OpenAI 兼容端点 | Ollama / vLLM / LM Studio 本地端点 |
| 语料 | 公开/自建脱敏模拟语料 | 同一套脱敏语料，禁止真实内部资料 |
| 向量库 | 本地 ChromaDB | 本地 ChromaDB |
| Embedding | 本地 `bge-small-zh-v1.5` | 本地 `bge-small-zh-v1.5` |
| 网络 | 需要访问云 LLM（用户已配置 Key） | 可完全无外网 |
| 启动脚本 | `scripts\start_demo.bat` | `scripts\start_offline.bat` |
| 配置样例 | `profiles/demo.env` | `profiles/offline.env` |
| 安全 | PII 脱敏 + 注入防护开启 | 同样开启 |
| 验证重点 | 可访问、可提问、有证据、有评测 | 无外网也能启动、检索与回答 |

## 二、demo 启动

```powershell
scripts\start_demo.bat
```

前提：根目录 `.env` 已配置 `DEEPSEEK_API_KEY`，并已建库：

```powershell
python scripts\build_ops_kb.py --recreate
```

打开：<http://127.0.0.1:8000/>

## 三、offline 启动

1. 启动本地模型：

```powershell
ollama serve
ollama pull qwen2.5:7b
```

2. 建库：

```powershell
python scripts\build_ops_kb.py --recreate
```

3. 启动服务：

```powershell
scripts\start_offline.bat
```

4. 自检：

```powershell
python scripts\check_provider.py
```

预期输出 `profile=offline`、`provider=local`，并能完成一次最小 chat 调用。

## 四、适配边界

- 本项目不提供模型权重下载和真实政企部署包，离线档只证明**代码与配置可适配**。
- 不接涉密资料、不做驻场、不做私有化交付；边界见 `docs/career/06-compliance.md`。
- 本地 LLM 能力弱于云端模型时，回答质量会下降；离线档重点验证链路、边界与安全，不追求与 demo 同分。
- 代码沙箱仍是进程级隔离，不是容器级强隔离。
- `MemorySaver` 仍是进程内记忆，重启后会话丢失。

## 五、面试话术

> “我把同一个 Agent 内核拆成 demo 和 offline 两个 profile：demo 用云模型方便验证，offline 只替换 OpenAI 兼容端点，向量库、检索层、过滤、脱敏和评测完全复用。这个设计不是为了做私有化交付，而是为了证明我知道受限环境里哪些东西必须本地化、哪些边界不能碰。”
