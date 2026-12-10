# 项目说明

Agent的项目记录，方便后续持续更新与展示。

## 本地部署

### 1) 环境准备
- Python `3.12+`
- 包管理建议：`uv`（也支持 `pip`）
- Docker / Docker Compose（用于启动 MySQL 和 Milvus 依赖）

### 2) 使用 pyproject 安装依赖
在项目根目录执行：

```bash
# 方式 A：推荐（uv）
# 显式使用 uv 管理的 Python，避免自动选中 Conda 的基础解释器
uv venv --managed-python --python 3.12
uv sync

# 运行服务
uv run python backend/app.py
# 或
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

Windows 上如果已有环境在 `import torch` 时出现 `WinError 1114` / `c10.dll`
初始化失败，先检查 `.venv/pyvenv.cfg` 的 `home` 是否指向 Anaconda。旧版 Conda
附带的 VC 运行库可能与 PyTorch 不兼容。可以保留已安装的依赖，用 uv 管理的 Python
重建环境入口，然后验证导入：

```powershell
uv venv --allow-existing --managed-python --python 3.12
uv sync --locked
uv run python -c "import torch; print(torch.__version__); print(torch.rand(2, 2))"
```

也可以通过 `--python` 指定已安装的 python.org 官方 Python 3.12 完整路径。
这类问题不需要修改系统或 Anaconda 目录中的 DLL。

```bash
# 方式 B：pip
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .

# 运行服务
python backend/app.py
# 或
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### 3) 创建 `.env` 文件
在项目根目录新建 `.env`，可直接使用下面模板：

```env
# ===== Model =====
ARK_API_KEY=your_ark_api_key
MODEL=your_model_name
BASE_URL=https://your-llm-endpoint/v1

# ===== 本地稠密向量（langchain_huggingface，默认 BAAI/bge-m3）=====
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
DENSE_EMBEDDING_DIM=1024

# ===== Rerank (可选，不配则自动降级) =====
RERANK_MODEL=your_rerank_model
RERANK_BINDING_HOST=https://your-rerank-host
RERANK_API_KEY=your_rerank_api_key

# ===== Milvus =====
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530

# ===== BM25 稀疏统计持久化（默认 data/bm25_state.json，可改路径）=====
# BM25_STATE_PATH=/path/to/bm25_state.json

# ===== Tools （可选）=====
AMAP_WEATHER_API=https://restapi.amap.com/v3/weather/weatherInfo
AMAP_API_KEY=your_amap_api_key

```

RAG 相关性评分和查询重写路由使用 JSON Output（`response_format.type=json_object`），
并由 Pydantic 校验字段与枚举。对应模型需要支持 JSON Output。这里显式指定
`method="json_mode"`，避免 LangChain 默认的 `json_schema` 请求被 DeepSeek 等接口拒绝；
也不依赖思考模式下可能不支持的强制 `tool_choice`。

### 4) Docker 部署（MySQL 和 Milvus）
`docker-compose.yml` 包含 MySQL 及 Milvus 相关组件（`etcd` / `minio` / `standalone` / `attu`）。先在 `.env` 配置 `MYSQL_PASSWORD`，再启动服务。

```bash
# 启动数据库依赖
docker compose up -d

# 查看服务状态
docker compose ps

# 查看日志（可选）
docker compose logs -f standalone
```

如果 Docker Engine 安装在 WSL2 Ubuntu 中，在 Ubuntu 终端进入项目目录
（Windows 的 E 盘对应 `/mnt/e`）后执行上述命令；当前用户没有 Docker socket
权限时，在 `docker` 前加 `sudo`。Windows 上的 Python 后端仍可通过
`127.0.0.1:19530` 连接已发布端口的 Milvus。

只启动 MySQL 时，在 WSL Ubuntu 的项目目录执行：

```bash
cd /mnt/e/python_code/my_rag/SuperMew
sudo docker compose up -d mysql
sudo docker compose ps mysql
```

MySQL 使用固定镜像 `mysql:8.0.46`。Windows 上的 MySQL Workbench 可用 Standard TCP/IP 连接 `127.0.0.1:3307`，用户名 `root`，密码读取 `.env` 的 `MYSQL_PASSWORD`，默认数据库为 `supermew_service`。字段带中文注释，金额单位为分，时间为 UTC。

本机的业务数据保存在 E 盘 `volumes/mysql-data`。Compose 将该目录直接映射到 MySQL 容器的 `/var/lib/mysql`。WSL 和 Docker 启动后，容器按 `unless-stopped` 策略恢复，手动停止后可用上述命令再次启动。

业务查询已通过 PyMySQL 接入 MySQL，应用已移除 SQLite 订单查询与初始化代码。当前为后端固定 `u_customer` 的单用户演示模式，尚未提供账号登录系统。

商品、库存、活动、配送、订单、物流、退款、售后与维修进度直接查询。申请仅退款、退货退款、换货、维修、撤销待审核售后和取消未付款订单时，工具先生成确认卡片。预览只保存到 `pending_operations`，有效期为 15 分钟；用户点击确认后，后端使用保存的参数重新校验，以短事务写入业务数据和处理记录。同一操作编号重复确认会返回原结果。取消、过期或业务状态变化会终止该操作，需重新生成预览。

确认卡片通过 `GET /operations?session_id=...` 恢复最新状态，`POST /operations/{id}/confirm` 和 `/cancel` 接收 `session_id`。这两个接口由页面按钮调用，模型仅可调用准备预览的工具。新环境需要对目标数据库执行 `backend/sql/002_pending_operations.sql`，本机已创建该表。

会话正文仍由现有 JSON 存储管理，历史消息中的预览会在打开会话时读取 MySQL 中的最新操作状态。评测模块和数据集本次未迁移，旧评测中的 SQLite 初始化调用需要后续适配后才能运行。

业务结构已调整为时间型优惠活动与配送路线：`promotions` 共 16 个活动，生效条件为 `starts_at <= UTC_TIMESTAMP() AND UTC_TIMESTAMP() < ends_at`，可通过 `current_promotions` 视图查询。每个订单最多使用一个活动，同一活动可对应多个订单。配送表 `delivery_rules` 使用独立的 `delivery_rule_id`，包含发货城市、收货城市、近似距离、运费和运输天数，订单通过外键关联，并保存下单时的城市、运费和优惠金额快照。路线采用上海、北京两个发货地，基础运费 500 分覆盖前 500 公里，每增加不足或满 500 公里加收 300 分，属于本项目的业务费率。默认用户为 `u_customer`。一次性结构迁移保存在 `backend/sql/001_activity_delivery_routes.sql`，当前数据库已经执行，请勿重复执行。

MinIO 使用 Milvus 维护的 `milvusdb/minio:RELEASE.2024-05-28T17-19-04Z` 同版本镜像。
原 `minio/minio` 仓库已不可匿名拉取；遇到旧配置的 `pull access denied` 时，应更新
镜像地址，而不是为此执行 `docker login`。如果其他镜像出现 `TLS handshake timeout`，
先检查 Docker daemon 的代理与网络，再顺序拉取，避免其他下载因一个失败而中断：

```bash
docker compose --parallel 1 pull
docker compose up -d
```

端口说明：
- MySQL：`3307`（容器内部为 `3306`）
- Milvus：`19530`
- Milvus 健康检查：`9091`
- MinIO API：`9000`
- MinIO Console：`9001`
- Attu：`8080`

### 5) 启动应用并访问
在 Milvus 启动后，运行后端应用：

```bash
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```


