# arXiv 论文调研与证据核验 Agent

**中文** · [English](README.en.md)

一个面向论文摘要的研究助手。它执行关键词与向量检索、结果融合、摘要读取和引用核验，返回可追溯的证据片段。提供 FastAPI 接口、后台任务、持久化断点、SSE 状态更新和可选模型调用。

**技术栈** · Python · FastAPI · SQLite · BM25 · RRF · PostgreSQL / pgvector（可选）· SSE

## 本地启动

前置环境为 Python 3.11 或以上。默认使用三条合成摘要和本地检索，直接运行即可验证主流程。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell 的激活命令为 `.venv\Scripts\Activate.ps1`。浏览器可打开 `http://127.0.0.1:8000/docs` 查看并调用接口。

```bash
curl 'http://127.0.0.1:8000/search?query=write-ahead%20logging&mode=hybrid'

curl -X POST 'http://127.0.0.1:8000/runs' \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does write-ahead logging use checkpoints?"}'

# 将 <id> 替换为创建任务时返回的 id
curl -N 'http://127.0.0.1:8000/runs/<id>/events'
curl 'http://127.0.0.1:8000/runs/<id>'
```

样例的 `demo-wal` 应出现在检索结果中。它是合成条目，因此 `url` 为 `null`。真实 arXiv 论文会返回原文链接。检索不到可用证据时，返回 `insufficient_evidence`。

## 接口与任务状态

| 方法与路径 | 行为 |
| --- | --- |
| `GET /health` | 查看当前索引文档数 |
| `GET /search` | 使用 `query` 检索，可选择 `keyword`、`vector` 或 `hybrid` |
| `POST /runs` | 提交研究任务并返回 202 |
| `GET /runs/{id}` | 查看任务状态、已完成的工具阶段、结果和错误 |
| `GET /runs/{id}/events` | 推送状态变化，最长约 40 秒，可重新连接 |
| `POST /runs/{id}/resume` | 恢复失败、排队或租约已过期的任务，已完成任务直接返回 |

## 工作流与实现

1. **定位候选**。BM25 对标题和摘要打分，字符与词项哈希向量提供另一组候选。RRF 融合两路排名。哈希向量是无需模型的轻量基线，语义效果需要单独测评。
2. **读取和筛选证据**。读取候选摘要。默认按问题词匹配抽取句子，也可以配置模型调用受限的 `read_abstracts` 工具，只有召回列表中的论文可读取。模型输出机器可读的 `paper_id` 和 `quote`。
3. **核验引用**。检查论文 ID 在本次召回范围内，且引文能在对应摘要逐字定位。接口输出的是证据及出处。这一规则只验证出处和引文，结论是否被充分支持仍需评审。
4. **持久化和接管**。SQLite 为每次运行保存检索候选及证据提取结果。工作进程以带租约的条件更新领取任务。续跑时跳过同一语料版本下已完成的阶段，旧进程无法覆盖新尝试。任务中断后通过恢复接口重新发起执行。

## 导入真实 arXiv 数据

从 [Kaggle arXiv 数据集](https://www.kaggle.com/datasets/Cornell-University/arxiv) 下载快照到本地。读取按行流式进行，默认最多索引 2,000 条，可指定一个明确的 arXiv 分类。

```bash
ARXIV_DATASET=./data/arxiv-metadata-oai-snapshot.json \
ARXIV_CATEGORY=cs.DB ARXIV_LIMIT=2000 \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

真实快照请自行下载并遵守数据许可，仓库仅提供合成摘要。此版本面向子集检索，纯 Python 索引会占用与文档数成比例的内存。

### 可选 PostgreSQL / pgvector

```bash
python -m pip install -r requirements-pg.txt
docker compose up -d postgres
ARXIV_PG_DSN='postgresql://arxiv:arxiv_local@127.0.0.1:5432/arxiv' \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

配置 DSN 后，向量列与查询交给 PostgreSQL。BM25 与任务库仍沿用本地实现。数据集版本作为向量关联键，避免更换语料时混用候选。

### 可选模型服务

设置 `ARXIV_LLM_BASE_URL`、`ARXIV_LLM_KEY`、`ARXIV_LLM_MODEL`，可接入兼容 Chat Completions 的服务。密钥只通过环境变量传入。启用后，请求问题和候选摘要会发往你配置的模型服务。模型调用失败会保留检索断点，可用恢复接口重试。

## 评测方法与验证范围

测试覆盖 BM25/向量结果融合、虚构引文过滤、SSE 输出、证据不足、模型失败后的断点恢复及过期任务接管。要比较检索质量，在固定的人工标注查询集上运行三个检索模式，计算 Recall@K，并分别记录引文可定位比例和 P95 响应时间。仓库尚无全量语料基准成绩。HTTP 服务用于本地演示，默认绑定环回地址。
