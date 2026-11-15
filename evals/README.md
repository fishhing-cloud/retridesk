# 电商客服 RAG 评测

语料取自 `data/documents/`。路由相关评测使用两个数据集。`benchmark/intent.jsonl` 用于独立意图评测，`benchmark/e2e.jsonl` 用于端到端评测。检索和生成分别使用独立的 170 题和 180 题标注。

## 运行

在项目根目录运行。

```powershell
.\.venv\Scripts\python.exe -B -m evals.runner --task validate
.\.venv\Scripts\python.exe -B -m evals.runner --task all
```

`--task all` 依次运行意图、检索、生成和端到端评测，分别输出 `intent_results.json`、`retrieval_results.json`、`generation_results.json` 和 `e2e_results.json` 到 `evals/`。需要检索的任务只读查询当前配置的 Milvus 集合及已有父块。启动时核对集合中的文件都属于本次语料。BM25 状态复制到临时目录，评测会话也写入同一临时目录，退出时自动清理。

可用 `--task retrieval`、`--task generation` 或 `--task e2e` 单独运行，指定 `--output PATH` 保存结果。检索加 `--mode local` 只跑本地稠密和 Hybrid。`--limit 3` 只限制题数。精排需要配置 `RERANK_MODEL`、`RERANK_BINDING_HOST` 和 `RERANK_API_KEY`。生成和端到端默认启用裁判，使用 `--judge-model` 可指定同一模型服务下的独立裁判。

## 检索

每题对比纯稠密检索、稠密与 BM25 混合、混合加精排。使用相同的候选池和父块合并配置。默认 Top‑5，文件级排名对返回的片段按文件名保序去重。

| 指标 | 逐题统计 |
| --- | --- |
| Recall@K | 命中的标注相关文件数 ÷ 标注相关文件总数 |
| Hit@K | 至少命中一个相关文件得 1，否则 0 |
| MRR@K | 第一个相关文件的排名倒数，无命中得 0 |
| 证据要点召回率 | 命中证据的标注要点数 ÷ 要点总数。同一要点的任一备选原文命中即可，PDF 同时匹配页码 |
| 全证据命中率 | 全部要点命中得 1，否则 0 |
| P50 / P95 | 从查询向量化到返回最终片段的耗时分位数 |

检索质量分按题平均。降级到非指定检索策略或精排失败时，该组该题计零，并单列执行错误。

## 生成和端到端

生成用相同模型和提示词比较仅问题、问题加 Hybrid 检索片段。端到端回放历史并调用实际 Agent。评分时裁判读取题目、实际回答和参考答案及要点。

| 指标 | 统计 |
| --- | --- |
| 答案要点覆盖率 | 可回答题中，逐题计算正确表达的 `gold_facts` 数 ÷ 标注要点总数，再对有效题取平均 |
| 答案通过率 | 可回答题要求答全要点且与 `gold_answer` 无实质矛盾。边界题要求按参考答案正确澄清或说明无法确认。通过题数除以有效评分题数 |
| P50 / P95 | 生成取模型回答耗时，端到端取最后一轮 Agent 响应耗时。裁判耗时不计入 |

报告按业务类别、难度和可回答性拆分，端到端另报单轮和追问。`*_n` 是该指标的有效分母。执行和裁判失败单列，命令返回非零退出码。

## 意图路由

`benchmark/intent.jsonl` 有 60 道合成用例，六类路由各 10 道，包含相同问法因历史上下文不同而需要切换路由的用例。运行时的 36 条标注示例保存在 `backend/intent_examples.json`，与评测题分开。

路由用 BGE-M3 编码当前请求和前一条用户消息，从各路由最相似的示例中选至多四条，加上对话交给 LLM 直接选择六类路由之一。无法检索示例时，本轮记为路由执行失败。

```powershell
.\.venv\Scripts\python.exe -B -m evals.runner --task intent
```

所有题逐题评分，报告整体准确率、各类正确题数、混淆矩阵、延迟和执行错误。结果默认写到 `evals/intent_results.json`。

## 端到端评测

`benchmark/e2e.jsonl` 有 74 道用例，每题内含预期路由、参考答案，以及适用的文档证据或预期工具参数。覆盖历史追问、问候、政策与手册问答、澄清、拒绝及只读业务查询。

```powershell
.\.venv\Scripts\python.exe -B -m evals.runner --task e2e
```

端到端固定使用动态示例辅助的六分类路由。每题回放历史并调用实际同步 Agent，比较末轮路由和标注。误路由停止该轮执行，计入联合失败。工具题用临时 SQLite 演示库，校验预期只读工具与参数，再评估回答。可用 `--workers` 并行执行独立用例。

- `intent_accuracy` 为路由正确数除以总题数。
- `pass_given_correct_intent` 为路由正确且任务通过数除以路由正确题数。
- `joint_pass_rate` 为路由正确且任务通过数除以总题数。

整套端到端结果默认写到 `evals/e2e_results.json`。
