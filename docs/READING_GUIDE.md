# agent-core 项目通读与初步学习大纲

适用范围：当前本地 `agent-core` 分支，包含 JSON Output 兼容修复与离线回归测试。
本大纲用于理解现状并形成改进问题清单；列出的候选方向不代表已经实现。

## 阅读方法

每个模块记录五项：输入是什么、输出是什么、调用谁、状态存在哪里、失败时发生什么。
先读本项目用到的 API，遇到概念再补官方文档。首轮以能解释业务调用链为目标，随后再深入算法与工程细节。

建议按三遍推进：

1. 建立地图：完成第 0—2 阶段，串起一次提问。
2. 理解核心：完成第 3—6 阶段，串起文档入库与 RAG 决策。
3. 审视质量：完成第 7—8 阶段，理解异步、状态和评估边界。

只读源码不需要启动服务。执行脚本前先看文件末尾：部分模块在导入时就初始化模型或连接服务；`test_langsmith_eval.py` 还会在顶层执行在线评估。

## 0. 项目地图与运行组成

阅读文件：

- `README.md`：先看项目概览、目录与架构、核心流程、本地部署；把 Todo 与已有实现分开。
- `pyproject.toml`：给依赖分类；`uv.lock` 只需知道它负责锁定版本。
- `.env.example`：区分回答模型、评分模型、Embedding、Rerank 和数据库连接配置。
- `docker-compose.yml`：理解服务、端口、挂载与健康检查。
- `main.py`：确认它目前只打印 LangChain 版本，服务入口在 `backend/app.py`。

需要掌握：虚拟环境与依赖锁定、配置与密钥的区别、HTTP 服务与数据库服务、Docker 镜像/容器/挂载/端口。

读完应能画出：Windows 的 Python 后端和本地 Embedding、外部模型 API、WSL2 的 Milvus/etcd/MinIO/Attu，以及它们的连接关系。

- [ ] 能解释为什么前端、模型、向量库不是同一个进程，以及每种数据保存在哪里。

## 1. 请求怎样进入系统

阅读文件与顺序：

1. `backend/app.py`：`create_app()`、`include_router()`、静态资源挂载。
2. `backend/schemas.py`：`ChatRequest`、`ChatResponse`、`RagTrace`。
3. `backend/api.py`：先读 `/chat` 和 `/chat/stream` 的入口，流生成器细节暂留第 7 阶段。
4. `frontend/script.js`：`handleSend()` 中构造请求的部分。
5. `frontend/index.html`：找到输入框、发送按钮和消息列表。

需要掌握：HTTP POST、JSON 请求体、FastAPI 路由、Pydantic 数据校验、前后端数据契约。

练习：在纸上写出一份聊天请求，追踪 `message`、`user_id`、`session_id` 分别传给谁；对照响应模型找出答案正文和检索 Trace。

- [ ] 能从发送按钮追到后端处理函数，并说明返回数据如何进入聊天气泡。

## 2. 外层 Agent 与知识库工具

阅读文件与重点：

- `backend/agent.py`：`create_agent_instance()`，再读 `chat_with_agent()`；先把会话存储和摘要视为已有组件。
- `backend/tools.py`：`search_knowledge_base()`；天气工具只需了解扩展方式。
- `backend/rag_pipeline.py`：此时只看 `run_rag_graph()` 和 `build_rag_graph()`，认识内部流程边界。

需要掌握：Chat Model、System/Human/AI/Tool Message、工具 schema、`@tool`、`create_agent()`、工具调用与普通文本回答的区别。

重点问题：模型怎样选择工具？工具结果怎样成为下一次模型调用的上下文？谁最终生成答案？为什么知识库工具每轮限制一次？

练习：画出“Agent → 知识库工具 → RAG 图 → 检索证据 → Agent 回答”的调用关系。

- [ ] 能解释外层 Agent 与内层 LangGraph 的不同职责。

## 3. 文档如何变成可检索知识

阅读顺序：

1. `backend/api.py`：`upload_document()`，确认原文件保存、覆盖旧索引和分块分流。
2. `backend/document_loader.py`：`load_document()`、`_split_page_to_three_levels()`、chunk ID 构造。
3. `backend/parent_chunk_store.py`：父块写入、按 ID 读取、按文件删除。
4. `backend/milvus_writer.py`：`write_documents()`，先把 Embedding 内部视为黑盒。
5. `backend/milvus_client.py`：`init_collection()`、`insert()`，认识字段与索引。

需要掌握：PDF/Word/Excel 文本抽取、递归字符分块、chunk overlap、父子分块、元数据、向量库 collection/schema、批量写入。

必须分清：默认 L1/L2/L3 大小为 1200/600/300 字符；L1/L2 存本地 JSON，L3 进入向量索引。MinIO 是 Milvus 的底层对象存储依赖，上传原文件仍保存在本地。

练习：用一段短文本手画父子块关系，标出 `chunk_id`、`parent_chunk_id`、`root_chunk_id`。另记下同名文档覆盖时的删除与写入顺序。

- [ ] 能解释一个上传文件会生成哪些数据，以及这些数据分别保存在哪里。

## 4. 文本表示：Dense 与 Sparse

阅读文件：`backend/embedding.py`。

建议顺序：

1. `_create_dense_embedder()`、`get_embeddings()`：先理解语义向量的输入输出。
2. `tokenize()`：看清实际分词行为。
3. `_sparse_vector_for_text_unlocked()`：对照 TF、DF、IDF、文档长度归一化理解计算。
4. `increment_add_documents()`、`increment_remove_documents()`、统计落盘函数。
5. `get_all_embeddings()`：确认两路表示怎样一同返回。

需要掌握：Embedding、向量维度、相似度、稠密/稀疏向量、BM25 的基本组成、语料统计更新。

注意：本项目用 BGE-M3 生成稠密向量，稀疏向量来自项目自实现的 BM25 式编码。阅读 `tokenize()` 时观察中文、英文和数字分别如何处理。

练习：选两句意思接近但用词不同的话，再选两句共享专有名词的话，说明两路检索各自可能发挥什么作用。

- [ ] 能解释混合检索为何需要两种表示，并理解统计量变化可能影响索引一致性。

## 5. 检索流水线：召回、融合、合并、精排

阅读顺序：

1. `backend/rag_utils.py`：`retrieve_documents()`、`resolve_candidate_k()`、`_finalize_retrieval()`。
2. `backend/milvus_client.py`：`hybrid_retrieve()`、`dense_retrieve()`。
3. `backend/rag_utils.py`：`_auto_merge_candidates()`、`_merge_to_parent_level()`、`dedupe_documents()`。
4. 同文件中的 `_rerank_documents()` 与 Trace 合并函数。

需要掌握：ANN、HNSW 的用途、内积相似度、RRF 名次融合、候选池与最终 top_k、Auto-merging、Rerank、降级与错误传播。

重点追踪：默认最终取 5 条、融合候选池取 15 条时，候选如何逐步变化；同父块命中数量如何触发合并；重排失败如何保留结果；检索失败和健康空结果现在是否能明确区分。

练习：手工模拟两路排名，画出“召回 → RRF → 父块合并 → 精排 → 最终证据”。首轮理解各阶段的必要性即可，HNSW 参数调优留到有评测之后。

- [ ] 能解释召回和精排的区别，以及为什么先合并再精排。

## 6. Agentic RAG：根据证据决定下一步

阅读文件与顺序：

1. `backend/rag_pipeline.py`：从 `build_rag_graph()` 反向读各节点。
2. `RAGState`、`GradeDocuments`、`RewriteStrategy`。
3. `retrieve_initial()`、`grade_documents_node()`。
4. `rewrite_question_node()`、`retrieve_expanded()`。
5. `backend/rag_utils.py`：Step-back、HyDE 的生成辅助函数。

需要掌握：LangGraph State/Node/Edge/条件边、状态更新、结构化输出、Pydantic 枚举校验、相关性判断、Step-back、HyDE。

特别关注：当前使用 `json_mode`；它与 `json_schema`、强制工具调用是不同的接口机制。模型返回合法 JSON 后，仍需校验字段和枚举。

当前能力边界：`complex` 是组合 Step-back 与 HyDE，不是子问题拆解；扩展检索之后直接结束图，没有再评分；答案生成交给外层 Agent。

练习：分别画出“第一次评分通过”和“第一次评分失败”的状态变化，并列出每条路径会增加哪些模型调用。

- [ ] 能解释它为何属于纠错式 Agentic RAG，以及其决策和停止边界。

## 7. 流式体验、会话记忆与并发

阅读文件与顺序：

1. `backend/agent.py`：`chat_with_agent_stream()` 的队列、后台 task、异步生成器和清理逻辑。
2. `backend/tools.py`：`set_rag_step_queue()`、`emit_rag_step()`、全局 Trace/计数状态。
3. `backend/api.py`：`chat_stream_endpoint()` 与 `StreamingResponse`。
4. `frontend/script.js`：`handleSend()` 的 ReadableStream/SSE 解析与 `handleStop()`。
5. `backend/agent.py`：`ConversationStorage`、`summarize_old_messages()`。

需要掌握：`async/await`、Task、Queue、异步生成器、跨线程投递、SSE、流缓冲与事件边界、AbortController、任务取消、会话摘要。

练习：追踪一条 `rag_step` 从同步工具到聊天气泡的完整路径；区分 content、rag_step、trace、error；再检查两个同时进行的请求是否可能共享队列、计数或 Trace。

停止链路需要逐层分析：浏览器断开、服务端任务取消和外部模型请求停止是不同环节，不能只根据按钮文字判断。

- [ ] 能解释为什么检索期间也能显示进度，以及当前全局状态为什么值得进一步验证。

## 8. 测试、效果评估与改进方向

阅读文件：

- `tests/test_rag_structured_output.py`：看 MockTransport 如何模拟模型服务，理解相关性路由、重写和非法输出测试。
- `test_langsmith_eval.py`：看 target、dataset、evaluator、会话隔离以及当前评分规则。
- `test_embedding.py`：认识 Embedding 连通性检查；它会实际加载模型。
- `backend/schemas.py`、`backend/rag_utils.py`：检查 Trace 中有什么、缺什么。

需要掌握：单元/契约/集成测试、Mock、独立评测集、gold evidence、Recall@k/MRR、答案正确性与忠实度、引用准确性、延迟、成本、消融实验。

必须分清：在线 Grader 决定一次查询的走向；离线评估衡量系统整体效果；4 项兼容性回归测试不代表问答准确率。现有 LangSmith evaluator 的字符集合重合规则只能做很粗的检查。

可执行的离线回归命令（在项目根目录）：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_rag_structured_output.py -v
```

练习：设计一份小型评测表，至少包含问题、参考答案、相关文档/片段、题型；另加无答案问题。明确哪些字段仅供评估，不能直接注入 Agent 上下文。

- [ ] 能提出一项候选改进，并说明对照方案、固定条件、质量指标与代价指标。

## 通读之后怎样确定改进方向

先记录证据，再选择实现；不要把候选方向直接写成已完成能力。

| 观察位置 | 待验证的问题 | 验证思路 |
| --- | --- | --- |
| 解析与分块 | 字符切分是否破坏标题、表格和上下文？ | 固定语料和问题，对比不同分块的检索及回答效果 |
| 混合检索 | Dense、Sparse、Rerank 各自贡献多少？ | 固定模型与索引，逐项开关做消融 |
| 查询重写 | 哪类问题真正受益，增加了多少调用？ | 按题型比较正确性、耗时和调用次数 |
| 证据与答案 | 回答中的结论是否都能找到依据？ | 标注 claim 与来源，检查引用准确性和无证据回答 |
| 状态与并发 | 两个请求会不会相互覆盖？ | 使用不同标识并发调用，检查队列、Trace、历史归属 |
| 文档更新 | 新文档处理失败是否影响旧知识？ | 在解析和写入阶段注入失败，检查索引一致性 |

建议采用统一笔记表：

| 模块/函数 | 输入与输出 | 状态位置 | 问题证据 | 候选改进 | 如何验证 |
| --- | --- | --- | --- | --- | --- |
| 例：相关性判断 | 问题+上下文 → yes/no | RAGState/Trace | 记录具体失败样例 | 调整判定标准 | 独立标注集比较，统计额外调用成本 |

完成通读的标志：能够独立画出入库链路和问答链路，解释主要技术为何放在该位置，并提出 2—3 项有明确验证方法的改进假设。

## 按需补充的官方资料

- FastAPI：只先看路由、Request Body、Response Model、文件上传：https://fastapi.tiangolo.com/tutorial/
- LangChain Tools：先看工具定义、参数 schema、返回结果：https://docs.langchain.com/oss/python/langchain/tools
- LangGraph：先看 StateGraph、State、Nodes、Edges 和条件边：https://docs.langchain.com/oss/python/langgraph/graph-api
- Milvus：使用与当前服务对应的 2.5.x 混合检索文档；注意官方示例也介绍原生 BM25，而本项目稀疏编码由应用侧实现：https://milvus.io/docs/v2.5.x/multi-vector-search.md
- Python 3.12 asyncio：先看创建任务、取消、线程间调度：https://docs.python.org/3.12/library/asyncio-task.html
- DeepSeek JSON Output：理解 json_object 与提示格式要求：https://api-docs.deepseek.com/guides/json_mode/
