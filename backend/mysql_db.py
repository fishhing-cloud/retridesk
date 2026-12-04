"""MySQL connections shared by business queries and confirmed operations."""

from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
import os

from dotenv import load_dotenv
import pymysql
from pymysql.cursors import DictCursor

load_dotenv()


def json_data(value):
    def encode(item):
        if isinstance(item, datetime):
            return item.replace(tzinfo=timezone.utc).isoformat()
        if isinstance(item, date):
            return item.isoformat()
        raise TypeError(f"Cannot serialize {type(item).__name__}")
    return json.loads(json.dumps(value, ensure_ascii=False, default=encode))


@contextmanager
def connect():
    db = pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3307")),
        user=os.getenv("MYSQL_USER", "root"), password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "supermew_service"), charset="utf8mb4",
        cursorclass=DictCursor, autocommit=False, connect_timeout=5, read_timeout=15, write_timeout=15,
        init_command="SET time_zone = '+00:00'",
    )
    try:
        # After an order-lock wait, quantity checks must see the last committed application.
        db.query("SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def fetch_all(db, sql, parameters=None):
    with db.cursor() as cursor:
        cursor.execute(sql, parameters)
        return list(cursor.fetchall())


def fetch_one(db, sql, parameters=None):
    with db.cursor() as cursor:
        cursor.execute(sql, parameters)
        return cursor.fetchone()


def execute(db, sql, parameters=None):
    with db.cursor() as cursor:
        return cursor.execute(sql, parameters)
