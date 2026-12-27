# 🏢 企业智能体助手 · Dify 工作流

面向企业内部员工的服务助手：问人事制度、IT 支持、财务报销、行政服务，系统自动识别问题类别 → 检索企业知识库 → 判断有没有依据 → 按依据生成回答；查不到就如实说明，并告诉员工该找哪个部门。

工作流既可以在 **Dify 平台** 上运行（在 `.env` 填 `DIFY_API_KEY` 即可），也可以由项目内置的 **Dify 风格工作流引擎** 在本地跑通——不配置任何外部服务也能完整使用。

## 能做什么

- **问题分类**：人事 / IT / 财务 / 行政 / 通用 5 类，带关键词打分的置信度
- **知识库检索**：5 篇制度文档（员工请假与考勤、福利与社保、IT 支持、财务报销、行政办公）自动切成 19 个知识片段，BM25 + 中文 bigram 检索，按类别过滤不串台
- **有依据才回答**：检索得分达到阈值才用资料作答，否则走兜底话术（说明没查到 + 指引到 HRBP / IT 服务台 8000 / 财务共享中心 8200），不硬编制度
- **双引擎 + 自动降级**：配置了 Dify 就调用 Dify 的对话接口，调用失败自动回退本地工作流，处理轨迹里会记录回退原因
- **会话与统计**：会话、消息、意图、情感、tokens、耗时全部存入 SQLite，可查会话记录和客服台统计
- **界面 + 接口**：Streamlit 员工服务台界面；FastAPI 提供对话、会话、知识库、统计等接口

## 处理流程

```mermaid
flowchart LR
    U[员工提问] --> CS[会话服务<br/>记录消息·情感·耗时]
    CS -->|配置了 DIFY_API_KEY| DIFY[Dify 应用<br/>POST /chat-messages]
    DIFY -.调用失败自动回退.-> WF
    CS -->|本地模式| WF[本地工作流引擎<br/>workflows/enterprise_assistant.yml]
    WF --> C[问题分类<br/>hr / it / finance / admin / general]
    C --> R[知识检索<br/>按类别过滤 · BM25]
    R --> IF{检索得分 ≥ 1.0 ?}
    IF -->|是| G[依据资料生成回答]
    IF -->|否| F[兜底：没查到 + 对应部门联系方式]
    G & F --> A[输出回答 + 参考来源 + 各节点执行轨迹]
```

## 工作流配置

流程写在 `workflows/enterprise_assistant.yml` 中，一个节点由 `id`、`type` 和参数描述，`next` / `then` / `else` 指定下一步，节点间用 `{{节点id.字段}}` 引用数据。

| 节点类型 | 作用 | 输出 |
|---|---|---|
| `start` | 入口，接收问题和员工 ID | `query`、`user_id` |
| `question-classifier` | 按关键词把问题分到人事 / IT / 财务 / 行政 / 通用 | `category`、`confidence` |
| `knowledge-retrieval` | 按类别过滤检索知识库 | `chunks`、`top_score`、`sources` |
| `if-else` | 条件分支（`>= > <= < == != contains`） | `result` |
| `llm` | 生成回答（离线模板 / DeepSeek / Dify） | `text`、`provider`、`tokens` |
| `answer` | 按模板渲染最终回答 | `answer` |
| `end` | 结束 | — |

加载工作流时会做校验：有且仅有一个 `start`、节点类型合法、`next/then/else` 指向存在的节点、`end` 不能再有 `next`、至少有一个 `answer`；运行时限制最多 20 步防止死循环。

## 快速开始

```bash
# 1. 安装依赖（Python 3.10+）
pip install -r requirements.txt

# 2. 启动界面 → http://localhost:8501
streamlit run app/streamlit_app.py

# 3. 或者启动 REST API → http://localhost:8000/docs
uvicorn app.api:app --reload --port 8000

# 4. 跑测试
pytest -q            # 31 passed
```

### 可选：接入 Dify 平台 / DeepSeek

```bash
cp .env.example .env    # Windows: copy .env.example .env
# 编辑 .env：
#   DIFY_API_KEY=app-xxxx                Dify 应用的 API Key（对话/Agent 应用）
#   DIFY_BASE_URL=https://api.dify.ai/v1 自部署填自己的 https://host/v1
#   DIFY_DATASET_ID=xxxx                 知识库 ID（调用检索接口时需要）
#   DEEPSEEK_API_KEY=sk-xxxx             本地工作流改用 DeepSeek 总结（失败自动回退模板）
```

- 配好 `DIFY_API_KEY` 后，界面选择"自动"或"Dify API"即走 Dify 的 `/chat-messages`；遇到 401、超时等异常会自动回退本地工作流，并在执行轨迹里标出。
- 想在 Dify 平台里搭同样流程：新建一个 Workflow 应用，照着 `workflows/enterprise_assistant.yml` 拖出「开始 → 问题分类器 → 知识检索 → 条件分支 → LLM → 结束」，把 `app/data/kb_docs.py` 里的 5 篇文档上传为知识库即可。

## 可以这样问

| 问题 | 类别 | 处理方式 |
|---|---|---|
| 年假有几天？没休完可以转到明年吗 | 人事 | 检索《员工请假与考勤制度》· 年假，依据作答 |
| 病假需要医院证明吗？病假工资怎么发 | 人事 | 检索 · 病假 |
| VPN 连不上怎么办，服务器地址是什么 | IT | 检索 · VPN 与远程办公 |
| 电脑蓝屏了怎么报修，备用机怎么借 | IT | 检索 · 电脑与设备申领 |
| 去上海出差住宿标准是多少，餐补一天多少 | 财务 | 检索 · 差旅标准（500 / 350 / 100） |
| 报销流程是什么，发票抬头有什么要求 | 财务 | 检索 · 报销流程 / 发票要求 |
| 会议室怎么预订，能订几个小时 | 行政 | 检索 · 会议室预订 |
| 今天食堂中午吃什么 | 通用 | 没有依据 → 兜底话术（指引联系综合服务台） |

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/chat/send` | 发消息：`{user_id, message, conversation_id?, mode?}` → 回答 + 意图 + 情感 + tokens + 耗时 + 来源 + 执行轨迹 |
| GET | `/api/v1/conversations?user_id=` | 会话列表 |
| GET | `/api/v1/conversations/{id}/messages` | 某个会话的全部消息 |
| GET | `/api/v1/knowledge/search?q=&category=&top_k=` | 知识库检索 |
| GET | `/api/v1/stats` | 客服台统计：会话数、消息数、tokens、平均耗时、意图与情感分布 |
| GET | `/healthz` | 健康检查 + Dify 配置状态 + 知识库统计 |

## 项目结构

```
dify-enterprise-assistant/
├── app/
│   ├── config.py            # 配置与 .env 读取
│   ├── data/kb_docs.py      # 5 篇内置制度文档
│   ├── knowledge_base.py    # 分段 + BM25 检索 + 类别过滤
│   ├── nlu.py               # 问题类别标签
│   ├── sentiment.py         # 员工情绪标签
│   ├── llm.py               # 离线模板 / DeepSeek 总结
│   ├── workflow_engine.py   # YAML 工作流引擎（7 种节点 + 校验 + 执行轨迹）
│   ├── dify_client.py       # Dify 官方 API 客户端
│   ├── chat_service.py      # 会话服务（SQLite + 双引擎调度 + 统计）
│   ├── api.py               # FastAPI 接口
│   └── streamlit_app.py     # Streamlit 员工服务台界面
├── workflows/enterprise_assistant.yml   # 工作流配置
├── tests/                   # 31 个测试
├── requirements.txt
├── .env.example
└── README.md
```

## 测试

`pytest -q` → **31 passed**，全部离线运行：

- `test_knowledge_base.py`：文档分段数量（5 篇 19 段）、类别过滤、各类问题命中、无关问题低分、分类与情感
- `test_workflow_engine.py`：完整人事问题链路的节点顺序、兜底分支、变量渲染、5 种配置错误、环路保护
- `test_dify_client.py`：用 `httpx.MockTransport` 验证三个 Dify 接口的路径、鉴权头、请求体与响应解析，以及 401、超时、未配置等情况
- `test_chat_service_api.py`：会话落库、多轮、越权与空消息校验、统计、Dify 模式、Dify 失败回退本地、FastAPI 各接口与错误码

## 设计说明

- **本地引擎对 Dify 工作流的还原**：实现了 Dify 工作流里常用的节点语义（分类 / 检索 / 分支 / LLM / 回答 + 变量引用），方便本地运行和单元测试；接入真实 Dify 应用直接用 `DifyClient`，会话服务已经处理好降级。
- **检索用 BM25 而不是向量**：19 个知识片段规模下 BM25 足够准、分数可解释；在 Dify 平台侧可以开启语义检索和 rerank。
- **问题分类是关键词规则**：确定、可测；Dify 平台里的问题分类器由大模型完成，接入真实 Dify 后泛化能力更好。
- **离线模式的回答是"摘录原文"而不是"总结"**：保证不改写制度条款；配置 `DEEPSEEK_API_KEY` 后由模型基于资料总结。
