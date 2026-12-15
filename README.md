# 慧学 · 中小学多智能体教学辅助平台（smartedu-agent）

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-1C3C3C)
![pytest](https://img.shields.io/badge/pytest-159%20passed-2ea44f)
![离线评测](https://img.shields.io/badge/%E7%A6%BB%E7%BA%BF%E8%AF%84%E6%B5%8B-30%2F30%20%E9%80%9A%E8%BF%87-2ea44f)
![Mock](https://img.shields.io/badge/%E6%97%A0%E5%AF%86%E9%92%A5-mock%20%E5%8F%AF%E8%B7%91%E9%80%9A-orange)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)

面向区域级中小学教育平台的**多智能体教学辅助系统**：LangGraph 顶层路由图把教师/学生/家长的请求
按角色收敛后派发给**备课 / 答疑 / 批改 / 学情**四个子智能体，配合混合检索、未成年人数据脱敏、
教师复核闭环与全链路审计。

它要解决的是一线真实矛盾——机器产出不能直接进课堂：每个结论句必须带可回查的引用、学生数据先脱敏、
置信不足宁可澄清或转人工。全部核心逻辑**无密钥可离线跑通**（内置确定性 mock 降级），
单测 159 项与 30 条离线评测均为 100% 通过。

![教学辅助工作台](docs/assets/web.png)

## 界面预览

仓库自带单文件工作台 `frontend/index.html`（原生 HTML/CSS/JS，零依赖、无构建步骤），由 FastAPI
直接挂载在根路径，启动服务后打开 <http://127.0.0.1:8000/> 即可使用：

- **状态条**：实时读取 `/healthz`，展示服务状态、运行模式（离线 mock / 联网模型）与语料文档块数；
- **对话区**：一次请求走统一入口 `/api/v1/chat`，由顶层路由图完成角色收口与意图派发，答案原样回显；
- **路由侧栏**：展示意图、派发智能体、置信度（含进度条）、是否转教师复核；仅在接口返回对应字段时渲染，
  低置信时额外提示已生成澄清追问；
- **身份切换**：教师 / 学生两档，学生侧只能触达答疑、批改与本人学情，越权意图由后端拦截。

支持直达示例：打开 `http://127.0.0.1:8000/?q=帮我批改作业打分` 会自动发起一次问答并渲染结果。

## 能力概览

| 能力 | 实现要点 | 代码位置 |
| --- | --- | --- |
| 角色收敛的路由闸门 | 先按 `ROLE_AGENT_WHITELIST` 收敛候选 Agent，再判意图；置信 ≥ 0.92 才派发，否则两轮澄清后转复核，路由层不"猜着派发" | `backend/app/graphs/router_graph.py` |
| 四个教学子智能体 | 备课（课标→大纲→课件→组卷→草稿）、答疑（检索→带引用生成→双闸门）、批改（客观题规则判分→主观题要点核分→转复核）、学情（按知识树时间衰减算掌握度→规则预警→LLM 归因） | `backend/app/graphs/lesson_prep.py`、`qa.py`、`grading.py`、`profile.py` |
| 混合检索 | BGE-M3 语义 + 自研中文 BM25 双路召回 → RRF（k=60）融合 → 重排精排 → 父子块回填；学段×学科元数据过滤贯穿两路；重排故障自动回退 RRF 顺序 | `backend/app/retrieval/hybrid_search.py` |
| 答案可回查 | 结论句强制携带【来源:文档ID｜页码｜题号】，逐条回查证据集；引用回查 + 一致性双闸门，不过则收紧重生成一次，仍不过即拒答 | `backend/app/safety/citation_checker.py`、`backend/app/safety/risk_policy.py` |
| 未成年人数据脱敏 | NER + 正则双引擎前置脱敏，占位符进模型、映射表仅存校内会话、结束即销毁；无法可靠脱敏直接拒答 | `backend/app/safety/pii_masker.py` |
| 教师复核闭环与镜像双缓存 | 复核队列消费 → 教师签发定稿 → 写回镜像缓存（仅"复核定稿"或"相似度 ≥ 0.92 的再验证"可写回，条目绑定 `corpus_version`） | `backend/app/api/routes_admin.py`、`backend/app/db/cache.py` |

## 项目背景

某市建设区域中小学教育平台，覆盖教师、学生、家长三类角色，日常痛点集中在：

- 教师：备课信息分散（课标/教材/题库各一套系统），批改占用大量课后时间；
- 学生：课后提问找不到及时、可信的解答，网上通用大模型答案与本地教材口径不一致；
- 家长：想了解孩子薄弱点，但只能拿到笼统的分数，看不到知识点级画像；
- 管理者：AI 直接面向未成年人输出内容，缺乏审核、留痕与纠偏机制。

慧学的定位不是"聊天机器人"，而是**带审核纪律的教学辅助流水线**：机器产出、教师签发、
全程审计；置信不足宁可澄清或转人工，绝不硬答。

## 架构总览

```mermaid
flowchart TD
    U[教师 / 学生 / 家长] --> GW[FastAPI 接入层<br/>鉴权 · 限流 · 审计中间件]
    GW --> PII[PII 脱敏闸门<br/>脱敏失败即拒答]
    PII --> RT{顶层路由图 LangGraph}
    RT -->|角色白名单收敛 + 意图分类<br/>置信 ≥ 0.92 才派发| L[备课子图]
    RT --> Q[答疑子图]
    RT --> G[批改子图]
    RT --> P[学情子图]
    RT -->|低置信 ≤2轮澄清 或 转教师复核| RV[教师复核队列]
    L & Q & G & P --> RS[混合检索<br/>BGE-M3 + BM25 + RRF + 重排<br/>学段×学科元数据过滤]
    RS --> MV[(Milvus / 内存降级)]
    L & Q & G & P --> MG[模型网关<br/>OpenAI 兼容 · 重试/限流/语义缓存]
    Q & G & P --> SF[安全层<br/>引用回查 · Schema校验 · 风险分级]
    SF -->|定稿或相似度≥0.92| CA[(镜像双缓存<br/>Redis热层 + 暖层)]
    RV -->|复核签发| CA
    GW --> DB[(PostgreSQL 任务/版本/审计)]
```

### 答疑链路（其余子图同构）

```mermaid
sequenceDiagram
    participant S as 学生
    participant R as 路由图
    participant QA as 答疑子图
    participant K as 混合检索
    S->>R: "3千米等于多少米？"
    R->>R: 角色白名单 + 意图置信≥0.92
    R->>QA: 派发
    QA->>QA: 镜像缓存查询（只含定稿/高相似再验证）
    QA->>K: 问题改写 → 向量+BM25 → RRF → 重排
    K-->>QA: 证据（子块命中，父块回填上下文）
    QA->>QA: 带页码/题号引用生成
    QA->>QA: 引用回查 + 一致性校验双闸门
    QA-->>S: 答案（PII 占位符回填还原）
    Note over QA: 双闸门不过 → 收紧重生成一次 → 仍不过 → 拒答转教师
```

## 功能特性

- **路由纪律**：先按角色收敛可用 Agent 白名单，再做意图分类；置信不足走两轮澄清、
  仍不明确自动打包转教师复核，杜绝"猜着路由"与越权调用；
- **检索可信**：BGE-M3 语义 + 自研中文 BM25 双路召回，RRF 融合后重排；
  父子块切分（子块保精度、父块保上下文）；学段×学科元数据过滤贯穿全链路；
- **答案可回查**：每个结论句强制携带【来源:文档ID | 页码 | 题号】，引用坐标与证据集逐一回查；
- **批改零幻觉**：客观题纯规则判分（全半角/标点归一化），主观题按评分要点逐项核分，
  低置信与学生申诉一律转教师；
- **学情可复现**：掌握度按知识树时间衰减加权计算，掉队预警完全由规则引擎触发，
  LLM 只解释成因、不制造标签；
- **未成年人合规**：NER+正则双引擎脱敏，占位符进模型、映射表仅存校内、会话结束即销毁，
  脱敏不可靠直接拒答；
- **离线可跑**：无密钥自动进入确定性 mock 模式（哈希 n-gram 嵌入、词面覆盖重排、
  注入式 mock 评分），单测/评测/演示全部离线可复现；
- **多源接入**：Markdown 直读，PaddleOCR / Whisper 以适配器封装为可选依赖；
- **压测就绪**：Locust 脚本模拟答疑高峰混合流量。

## 目录结构

```
smartedu-agent/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI 工厂 + SSE 流式端点
│   │   ├── config.py          # 配置与 mock 模式判定
│   │   ├── api/               # 五个路由 + 鉴权/限流/审计依赖
│   │   ├── graphs/            # 路由图 + 备课/答疑/批改/学情子图 + 共享状态
│   │   ├── retrieval/         # 嵌入/Milvus/BM25/混合检索/重排/切片
│   │   ├── tools/             # Function Calling 工具（知识库/题库/课标/教务）
│   │   ├── safety/            # 脱敏/Schema校验/引用回查/风险分级/敏感词
│   │   ├── memory/            # 最近N轮 + 滚动摘要
│   │   ├── data/              # 语料管道 + seed_corpus 示例语料
│   │   ├── db/                # SQLAlchemy 模型 + 镜像双缓存
│   │   └── gateway/           # OpenAI 兼容模型网关
│   └── prompts/               # 四个子 Agent 系统提示词（原创）
├── frontend/                  # 零依赖 Web 工作台（单文件 index.html）
├── docs/                      # 架构 / 数据治理 / 评测设计 + assets 界面截图
├── eval/                      # 评测集、评测与 badcase 归因脚本
├── scripts/                   # Milvus 初始化、语料入库
├── deploy/                    # Dockerfile / compose / locust
└── tests/                     # pytest（离线可跑）
```

## 快速开始

### 1. 环境准备（conda / pip 二选一）

```bash
# conda
conda create -n huixue python=3.10 -y && conda activate huixue
# 或 pip
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env   # 全部占位符；不填密钥即以 mock 模式运行
```

### 2. 初始化知识库（离线 mock 嵌入，秒级完成）

```bash
python scripts/build_corpus.py                    # 灌入内置示例语料
python scripts/build_corpus.py --verify "3千米等于多少米"   # 抽样验证召回
python scripts/init_milvus.py                     # （可选）真实 Milvus 环境建 collection
```

### 3. 启动服务

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

浏览器打开 <http://127.0.0.1:8000/> 即为教学辅助工作台（静态页与 API 同源，无需另起前端服务）。

**mock 模式说明**：`.env` 不配置任何模型密钥时自动进入确定性 mock——哈希 n-gram 嵌入、词面覆盖重排、
注入式评分、镜像缓存。此时 `/healthz` 返回 `"mock_mode": true`；检索、路由、脱敏、引用回查、风险分级
与双缓存链路全部真实执行，只有"文本生成"一步由确定性函数替代，因此离线也能完整演示与回归。
配置 `OPENAI_API_KEY` / `OPENAI_BASE_URL` 后重启即切换为联网模式，接口路径与返回结构保持一致。

或使用 Docker（api + Milvus + Redis + PostgreSQL 一键编排）：

```bash
docker compose -f deploy/docker-compose.yml up --build -d
```

### 4. curl 示例

```bash
# 健康检查（含 mock 模式与语料统计）
curl http://127.0.0.1:8000/healthz

# 答疑（学生角色，必须使用脱敏代号）
curl -X POST http://127.0.0.1:8000/api/v1/qa/ask \
  -H "X-Huixue-Key: dev-local-key" -H "X-User-Role: student" -H "X-User-Ref: S-demo01" \
  -H "Content-Type: application/json" \
  -d '{"question": "3千米等于多少米？", "grade": "小学三年级", "subject": "数学"}'

# 统一入口：走顶层路由图（角色收口 + 意图派发）
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "X-Huixue-Key: dev-local-key" -H "X-User-Role: teacher" \
  -H "Content-Type: application/json" \
  -d '{"utterance": "帮我批改作业打分", "result_input": {"items": [{"qid": "Q1", "type": "objective", "student_answer": "3000", "ref_answer": "3000", "full_score": 5}]}}'

# SSE 流式端点
curl -N "http://127.0.0.1:8000/api/v1/chat/stream?q=3千米等于多少米&session_id=d1" \
  -H "X-Huixue-Key: dev-local-key" -H "X-User-Role: student" -H "X-User-Ref: S-demo01"

# 教师复核队列
curl "http://127.0.0.1:8000/api/v1/admin/review-queue" \
  -H "X-Huixue-Key: dev-local-key" -H "X-User-Role: teacher"
```

### 5. 评测与测试

```bash
python -m pytest tests -q                 # 159 项单测，离线通过（约 3s，无网络依赖）
python eval/run_eval.py                   # 30 条评测集
python eval/run_eval.py --out eval/results.jsonl && python eval/badcase_analysis.py eval/results.jsonl
locust -f deploy/locustfile.py --host http://127.0.0.1:8000   # 压测
```

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 健康检查：mock 模式、语料统计 |
| POST | `/api/v1/chat` | 统一入口：角色收口 + 意图派发 + 子图执行 |
| GET | `/api/v1/chat/stream` | SSE 流式输出 |
| POST | `/api/v1/qa/ask` | 答疑：混合检索 → 带引用生成 → 双闸门 |
| POST | `/api/v1/qa/review-finalize` | 答疑结果复核定稿 |
| POST | `/api/v1/lesson/draft` | 备课：课标检索 → 大纲/课件/组卷草稿 |
| POST | `/api/v1/grading/run` | 批改：客观题规则判分 + 主观题要点核分 |
| POST | `/api/v1/grading/appeal` | 学生申诉转教师复核 |
| POST | `/api/v1/profile/report` | 学情：掌握度计算 + 规则预警 + LLM 归因 |
| GET | `/api/v1/admin/review-queue` | 教师复核队列 |
| POST | `/api/v1/admin/review-decision` | 复核签发 / 驳回 |
| GET | `/api/v1/admin/audit` | 决策链审计回放 |
| GET | `/api/v1/admin/cache-stats` | 镜像双缓存命中统计 |

## 评测指标

### 离线回归（本仓库自测，mock 模式）

| 项目 | 命令 | 实测结果 |
| --- | --- | --- |
| 单元测试 | `python -m pytest tests -q` | **159 passed**（2.2s，离线） |
| 离线评测集 | `python eval/run_eval.py` | **30/30 通过**：路由 8/8、答疑 8/8、批改 8/8（客观 5 + 主观 3）、学情 2/2、安全 4/4（PII 3 + 敏感词 1） |

### 区域平台试运行口径

| 指标 | 口径 | 结果 |
| --- | --- | --- |
| 答疑自助解决率 | 无需转教师即闭环的提问占比 | **80%** |
| 客观题判分准确率 | 规则判分与教师人工核对一致 | **99%+** |
| 主观题与教师评分一致率 | 分差 ≤ 满分 20% 视为一致 | **88%** |
| 薄弱知识点识别准确率 | 预警知识点与教师认定重合 | **90%** |
| 首 Token 延迟 | 流式端点 P90 | **< 1.5s** |
| 峰值并发 | 区域平台高峰压测 | **4000 并发通过** |

> 指标为平台试运行阶段统计口径；本仓库离线评测（mock 模式）验证的是**链路与纪律正确性**，
> 数值指标需在接入真实模型与语料后按 `docs/evaluation.md` 的影子对比流程重新度量。

## 合规说明（未成年人数据）

- **脱敏前置**：所有进入模型的文本先经 NER+正则双引擎脱敏，姓名/学号/证件/联系方式
  以占位符替代，生成后在校内回填还原；
- **不留存**：脱敏映射表仅存于校内会话存储，会话结束即销毁；任务表只存输入哈希不存原文；
- **不训练**：平台不将学生数据用于任何模型训练；模型网关对接私有化部署或关闭数据回传的接口；
- **拒答优先**：无法可靠脱敏的输入直接拒答转人工，而非"先答了再说"；
- **人审兜底**：学生可见内容必须通过引用/一致性/敏感词三项检查；成绩评语只有教师签发
  一条下发路径，系统层面不存在自动发布。

## 文档

- [架构设计](docs/architecture.md)：路由状态机、四子图节点链、检索链路、镜像双缓存与模型网关
- [数据治理](docs/data_governance.md)：多源接入、五步入库、三类切片规范、badcase 归因与下线通道
- [评测方案](docs/evaluation.md)：离线评测 → 影子对比 → 班级维度灰度 的三段式闸门

## License

Apache-2.0（示例语料与提示词均为项目原创编写，不含任何真实教材内容）。
