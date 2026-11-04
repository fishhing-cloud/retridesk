"""Explicit demo setup. Run from project root: python backend/seed_orders.py."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from order_store import OrderStore


def seed_demo_orders(path=None, user_id="u_demo"):
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("需要有效的请求用户身份")
    path = OrderStore(path).path
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp = lambda delta: (now - delta).isoformat()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS products (
                sku TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                price_cents INTEGER NOT NULL, inventory INTEGER NOT NULL,
                tags TEXT NOT NULL, description TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS orders (
                user_id TEXT NOT NULL, order_id TEXT NOT NULL, status TEXT NOT NULL,
                total_cents INTEGER NOT NULL, created_at TEXT NOT NULL, paid_at TEXT,
                shipped_at TEXT, delivered_at TEXT, tracking_no TEXT, receiver_city TEXT,
                PRIMARY KEY(user_id, order_id));
            CREATE TABLE IF NOT EXISTS order_items (
                user_id TEXT NOT NULL, order_id TEXT NOT NULL, sku TEXT NOT NULL,
                name TEXT NOT NULL, quantity INTEGER NOT NULL, unit_price_cents INTEGER NOT NULL,
                customized INTEGER NOT NULL, PRIMARY KEY(user_id, order_id, sku),
                FOREIGN KEY(user_id, order_id) REFERENCES orders(user_id, order_id),
                FOREIGN KEY(sku) REFERENCES products(sku));
            CREATE TABLE IF NOT EXISTS refunds (
                user_id TEXT NOT NULL, order_id TEXT NOT NULL, refund_id TEXT NOT NULL,
                status TEXT NOT NULL, amount_cents INTEGER NOT NULL,
                PRIMARY KEY(user_id, refund_id),
                FOREIGN KEY(user_id, order_id) REFERENCES orders(user_id, order_id));
        """)
        db.executemany("INSERT OR IGNORE INTO products VALUES (?,?,?,?,?,?,?)", [
            ("SKU-HEADSET", "降噪耳机 Pro", "数码", 29900, 42, "耳机,降噪", "头戴式主动降噪耳机"),
            ("SKU-MUG-CUSTOM", "定制马克杯", "家居", 3900, 200, "定制,杯子", "支持印字的定制杯，定制商品不适用7天无理由"),
            ("SKU-TEE", "纯棉T恤", "服饰", 7900, 0, "衣服,基础款", "基础纯棉短袖"),
        ])
        db.executemany("INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (user_id, "ORD10001", "shipped", 29900, stamp(timedelta(days=3)),
             stamp(timedelta(days=3)), stamp(timedelta(days=2)), None, "SF1234567890", "上海"),
            (user_id, "ORD10002", "delivered", 3900, stamp(timedelta(days=20)),
             stamp(timedelta(days=20)), stamp(timedelta(days=19)), stamp(timedelta(days=12)), "YT998877", "北京"),
            (user_id, "ORD10003", "paid", 7900, stamp(timedelta(hours=5)),
             stamp(timedelta(hours=5)), None, None, None, "杭州"),
        ])
        db.executemany("INSERT OR IGNORE INTO order_items VALUES (?,?,?,?,?,?,?)", [
            (user_id, "ORD10001", "SKU-HEADSET", "降噪耳机 Pro", 1, 29900, 0),
            (user_id, "ORD10002", "SKU-MUG-CUSTOM", "定制马克杯", 1, 3900, 1),
            (user_id, "ORD10003", "SKU-TEE", "纯棉T恤", 1, 7900, 0),
        ])


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description="建表并导入固定演示用户 u_demo 的订单，不覆盖已有记录")
    parser.add_argument("--db", type=Path, help="SQLite 文件路径，默认使用 ORDER_DB_PATH 或 data/orders.sqlite3")
    args = parser.parse_args()
    seed_demo_orders(args.db)
    store = OrderStore(args.db)
    print(f"演示订单初始化完成：{store.path.resolve()}")
    print(f"用户 u_demo，订单数 {len(store.query('list_orders', 'u_demo')['orders'])}")


if __name__ == "__main__":
    main()
