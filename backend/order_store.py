"""SQLite demo commerce repository. All amounts are integer cents; times are UTC.
Queries open an existing database in read-only mode; setup lives in seed_orders.py.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3


class OrderDatabaseNotInitialized(RuntimeError):
    """Operator must explicitly initialize the database before serving queries."""


class OrderStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("ORDER_DB_PATH") or
                         Path(__file__).resolve().parents[1] / "data" / "orders.sqlite3")

    @contextmanager
    def connect(self):
        if not self.path.is_file():
            raise OrderDatabaseNotInitialized("订单数据库尚未初始化，请先运行 python backend/seed_orders.py")
        connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"orders", "order_items", "products", "refunds"}.issubset(tables):
                raise OrderDatabaseNotInitialized("订单数据库缺少业务表，请先运行 python backend/seed_orders.py")
            yield connection
        finally:
            connection.close()

    @staticmethod
    def visible_order(db, user_id, order_id):
        row = db.execute("SELECT order_id,status,total_cents,created_at,paid_at,shipped_at,"
                         "delivered_at,tracking_no,receiver_city FROM orders WHERE user_id=? AND order_id=?",
                         (user_id, order_id)).fetchone()
        if row is None:
            raise LookupError("订单不存在或当前用户无权访问")
        return dict(row)

    def query(self, action, user_id, value=""):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("需要有效的请求用户身份")
        with self.connect() as db:
            if action == "list_orders":
                return {"orders": [dict(row) for row in db.execute(
                    "SELECT order_id,status,total_cents FROM orders WHERE user_id=? ORDER BY created_at DESC LIMIT 20",
                    (user_id,))]}
            if action == "search_products":
                return {"products": [dict(row) for row in db.execute(
                    "SELECT * FROM products WHERE instr(name || category || tags || description, ?) > 0 LIMIT 5",
                    (value,))]}
            if action in ("get_product_detail", "check_inventory"):
                row = db.execute("SELECT * FROM products WHERE sku=?", (value,)).fetchone()
                if row is None:
                    raise LookupError("未找到该商品，请先搜索商品获取 SKU")
                return ({"sku": row["sku"], "inventory": row["inventory"]}
                        if action == "check_inventory" else dict(row))
            order = self.visible_order(db, user_id, value)
            if action == "get_order":
                return order
            if action == "get_order_items":
                items = [dict(row) for row in db.execute(
                    "SELECT sku,name,quantity,unit_price_cents,customized FROM order_items WHERE user_id=? AND order_id=?",
                    (user_id, value))]
                for item in items:
                    item["customized"] = bool(item["customized"])
                return {"order_id": value, "items": items}
            if action == "track_shipment":
                events = [{"status": status, "at": order[field]} for field, status in
                          [("paid_at", "warehouse"), ("shipped_at", "in_transit"), ("delivered_at", "delivered")]
                          if order[field]]
                return {"order_id": value, "tracking_no": order["tracking_no"],
                        "city": order["receiver_city"], "events": events,
                        "source": "demo_order_timestamps", "live_carrier_tracking": False}
            if action == "get_refund_status":
                return {"order_id": value, "refunds": [dict(row) for row in db.execute(
                    "SELECT refund_id,status,amount_cents FROM refunds WHERE user_id=? AND order_id=?",
                    (user_id, value))]}
            raise ValueError("不支持的查询")
