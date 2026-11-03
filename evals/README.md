# 电商政策 RAG 评测

语料和三个 JSONL 数据集来自 [JEEn-wang/Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 的 Git 树 `2a12a62382a8c3ec033fa9a5b19b9b23b8780ab8`，保留原始内容和 MIT 许可证。评分设计参考 [上游评测报告](https://github.com/JEen-wang/Adaptive-rag/blob/HEAD/eval/MEASURED.md)。

在项目根目录运行。

```powershell
.\.venv\Scripts\python.exe -m evals.runner --task validate
.\.venv\Scripts\python.exe -m evals.runner --task retrieval --mode dense --k 3 --output data/eval/dense.json
.\.venv\Scripts\python.exe -m evals.runner --task retrieval --mode hybrid --k 3 --output data/eval/hybrid.json
.\.venv\Scripts\python.exe -m evals.runner --task retrieval --mode production --k 3 --output data/eval/production.json
.\.venv\Scripts\python.exe -m evals.runner --task generation --limit 3 --judge --output data/eval/generation.json
.\.venv\Scripts\python.exe -m evals.runner --task e2e --limit 3 --output data/eval/e2e.json
```

校验只读文件。其余任务要求 Milvus 可用且 Embedding 模型可加载。生成和端到端任务使用本地配置的模型 API 并产生调用费用。`--limit` 限制题数，语料仍完整入库。每次运行创建随机命名的独立集合，正常退出或异常回收时删除该集合。父块、BM25 统计和测试会话放在临时目录。强制结束进程时可能遗留 `supermew_eval_` 前缀的集合。

- **检索**报告 P@1、P@k、R@k、Hit@k、MRR@k 和 P50/P95。上游标签是文档 ID，因此先按文件名去重后评分。生产检索先取 k 个片段，去重后可能少于 k 篇文档。P@k 的分母是实际返回的文档数，与上游 Precision 定义一致。Dense 和 Hybrid 关闭精排并保留父块合并，Production 使用现有精排配置。逐题记录实际检索模式及精排失败，避免把降级当成原策略。
- **生成**用同一模型比较无上下文和有检索证据两种输入，报告关键词命中和延迟。可选同模型裁判用相同检索证据核对两组答案，并报告实际评分题数。关键词命中和模型裁判各有局限，逐题正确性仍需要人工核查。该任务测的是控制变量的生成对照，完整 Agent 路径由端到端任务覆盖。
- **端到端**调用现有同步 Agent，报告可支持用例的关键词命中、检索路径和延迟。订单、库存、转人工、确认和带拒答标签的用例逐题标记跳过。100 条意图题原样保存，留待实现兼容的意图分类接口后评分。

逐题失败留在报告中，失败行计入检索与关键词指标分母，命令返回非零退出码。参考标签只在评分端使用。报告中的本地结果与上游结果需按索引、模型、去重规则、裁判和样本范围分别解释。
