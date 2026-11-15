"""Offline SQLite, tool execution and chat/SSE integration tests."""

import asyncio
from contextlib import closing
import hashlib
import importlib.util
import json
import os
import sqlite3
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))
import intent_router
from tools import build_commerce_tools, create_request_agent, checked_tool_answer
from order_store import OrderStore
from seed_orders import seed_demo_orders


class ToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        # This fake only models business function calls; context JSON has its own tests.
        raise NotImplementedError("Structured context output is not simulated by this tool model")


def tool_model(name="get_order", arguments=None):
    return ToolModel(responses=[
        AIMessage(content="", tool_calls=[{
            "name": name, "args": arguments or {"order_id": "ORD10001"}, "id": "call_1",
        }]),
        AIMessage(content="演示订单 ORD10001 已发货，金额299元。"),
    ])


class CommerceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "orders.sqlite3"
        self.store = OrderStore(self.path)
        seed_demo_orders(self.path, "alice")
        self.trace = {}
        self.tools = {t.name: t for t in build_commerce_tools("alice", self.trace, self.store)}

    def invoke(self, name, **args):
        return self.tools[name].invoke(args)

    def test_order_items_inventory_and_refunds(self):
        self.assertEqual(self.invoke("get_order", order_id="ORD10001")["output"]["total_cents"], 29900)
        item = self.invoke("get_order_items", order_id="ORD10002")["output"]["items"][0]
        self.assertTrue(item["customized"])
        self.assertEqual(self.invoke("get_refund_status", order_id="ORD10001")["output"]["refunds"], [])
        self.assertEqual(self.invoke("check_inventory", sku="SKU-TEE")["output"]["inventory"], 0)
        self.assertEqual(self.invoke("search_products", query="耳机")["output"]["products"][0]["sku"], "SKU-HEADSET")
        self.assertFalse(self.invoke("get_product_detail", sku="SKU-NONE")["success"])

    def test_shipping_state_not_fabricated(self):
        paid = self.invoke("track_shipment", order_id="ORD10003")["output"]
        self.assertIsNone(paid["tracking_no"])
        self.assertEqual([e["status"] for e in paid["events"]], ["warehouse"])
        delivered = self.invoke("track_shipment", order_id="ORD10002")["output"]
        self.assertEqual(delivered["events"][-1]["status"], "delivered")
        self.assertFalse(delivered["live_carrier_tracking"])

    def test_identity_is_hidden_and_scoped(self):
        seed_demo_orders(self.path, "bob")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE orders SET total_cents=1 WHERE user_id='bob' AND order_id='ORD10001'")
            db.execute("INSERT INTO orders SELECT user_id,'PRIVATE1',status,total_cents,created_at,paid_at,"
                       "shipped_at,delivered_at,tracking_no,receiver_city FROM orders "
                       "WHERE user_id='bob' AND order_id='ORD10001'")
        self.assertEqual(self.invoke("get_order", order_id="ORD10001")["output"]["total_cents"], 29900)
        missing = self.invoke("get_order", order_id="PRIVATE1")
        self.assertFalse(missing["success"])
        self.assertEqual(missing, self.invoke("get_order", order_id="UNKNOWN"))
        self.assertNotIn("PRIVATE1", str(self.invoke("list_orders")))
        for entry in self.tools.values():
            self.assertNotIn("user_id", entry.args)

    def test_parameter_validation_and_trace(self):
        self.assertFalse(self.invoke("get_order", order_id="' OR 1=1 --")["success"])
        self.assertFalse(self.invoke("search_products", query=" ")["success"])
        self.assertTrue(self.trace["tool_used"])
        self.assertFalse(self.trace["tool_calls"][0]["success"])

    def test_initialization_is_idempotent(self):
        before = self.store.query("get_order", "alice", "ORD10001")
        seed_demo_orders(self.path, "alice")
        self.assertEqual(before, self.store.query("get_order", "alice", "ORD10001"))
        self.assertEqual(len(self.store.query("list_orders", "alice")["orders"]), 3)

    def test_sql_failure_is_structured(self):
        store = Mock()
        import sqlite3
        store.query.side_effect = sqlite3.OperationalError("private database path")
        tools = {t.name: t for t in build_commerce_tools("alice", {}, store)}
        result = tools["get_order"].invoke({"order_id": "ORD10001"})
        self.assertFalse(result["success"])
        self.assertNotIn("private", str(result))

    def test_missing_database_does_not_create_file_or_directory(self):
        path = Path(self.temp.name) / "absent" / "orders.sqlite3"
        tools = {t.name: t for t in build_commerce_tools("alice", {}, OrderStore(path))}
        result = tools["list_orders"].invoke({})
        self.assertFalse(result["success"])
        self.assertIn("尚未初始化", result["error"])
        self.assertFalse(path.parent.exists())

    def test_missing_schema_does_not_create_tables(self):
        path = Path(self.temp.name) / "empty.sqlite3"
        with closing(sqlite3.connect(path)):
            pass
        before = path.read_bytes()
        tools = {t.name: t for t in build_commerce_tools("alice", {}, OrderStore(path))}
        result = tools["list_orders"].invoke({})
        self.assertFalse(result["success"])
        self.assertIn("缺少业务表", result["error"])
        self.assertEqual(before, path.read_bytes())

    def test_new_user_has_no_orders_and_query_leaves_database_unchanged(self):
        before = hashlib.sha256(self.path.read_bytes()).digest()
        tools = {t.name: t for t in build_commerce_tools("new_user", {}, self.store)}
        self.assertEqual(tools["list_orders"].invoke({})["output"]["orders"], [])
        self.assertFalse(tools["get_order"].invoke({"order_id": "ORD10001"})["success"])
        self.assertTrue(self.invoke("get_order", order_id="ORD10001")["success"])
        self.assertEqual(before, hashlib.sha256(self.path.read_bytes()).digest())

    def test_connection_enforces_read_only(self):
        with self.store.connect() as db:
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM orders")

    def test_all_failed_tools_cannot_claim_success(self):
        self.invoke("get_order", order_id="UNKNOWN")
        answer = checked_tool_answer("已退款", self.trace)
        self.assertIn("查询未成功", answer)
        self.assertNotIn("已退款", answer)

    def test_weather_adapter_records_real_failure(self):
        trace = {}
        with patch("langchain.agents.create_agent") as factory, patch(
            "tools.get_current_weather", return_value="天气服务未配置",
        ):
            create_request_agent(tool_model(), "alice", trace)
            weather = next(t for t in factory.call_args.kwargs["tools"] if t.name == "weather")
            self.assertEqual(weather.invoke({"location": "上海"}), "天气服务未配置")
        self.assertFalse(trace["tool_calls"][0]["success"])

    def test_real_langgraph_tool_loop(self):
        with patch.dict(os.environ, {"ORDER_DB_PATH": str(self.path)}):
            trace = {}
            agent = create_request_agent(tool_model(), "alice", trace)
            result = agent.invoke({"messages": [HumanMessage(content="查ORD10001")]})
        tool_message = next(m for m in result["messages"] if m.type == "tool")
        self.assertEqual(json.loads(tool_message.content)["output"]["status"], "shipped")
        self.assertTrue(trace["tool_calls"][0]["success"])


class ChatIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_commerce_chat_test", BACKEND / "agent.py")
        cls.chat = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: cls.chat}), patch(
            "langchain.chat_models.init_chat_model", return_value=tool_model(),
        ):
            spec.loader.exec_module(cls.chat)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = patch.dict(os.environ, {"ORDER_DB_PATH": str(Path(self.temp.name) / "orders.sqlite3")})
        self.env.start()
        self.addCleanup(self.env.stop)
        seed_demo_orders(Path(self.temp.name) / "orders.sqlite3", "alice")
        self.chat.storage = self.chat.ConversationStorage(str(Path(self.temp.name) / "history.json"))

    def route(self, messages):
        return messages, None, {"strategy": "TOOL", "tool_used": False, "tool_name": ""}

    def test_router_accepts_order_tool_without_importing_rag(self):
        mock_model = Mock()
        mock_model.with_structured_output.return_value.invoke.return_value = self.chat.RequestRoute(
            strategy="TOOL", query="查ORD10001",
        )
        with patch.object(self.chat, "model", mock_model), patch.object(
            intent_router, "semantic_examples", return_value=[],
        ):
            _, reply, trace = self.chat.prepare_answer([HumanMessage(content="查ORD10001")])
        self.assertIsNone(reply)
        self.assertEqual(trace["strategy"], "TOOL")
        prompt = mock_model.with_structured_output.return_value.invoke.call_args.args[0][0].content
        self.assertIn("订单", prompt)

    def test_sync_records_actual_tool_and_history(self):
        with patch.object(self.chat, "prepare_answer", side_effect=self.route), patch.object(
            self.chat, "model", tool_model(),
        ):
            response = self.chat.chat_with_agent("查ORD10001", "alice", "s1")
        self.assertIn("299", response["response"])
        self.assertTrue(response["rag_trace"]["tool_calls"][0]["success"])
        saved = self.chat.storage._load()["alice"]["s1"]["messages"][-1]
        self.assertTrue(saved["rag_trace"]["tool_used"])
        from schemas import ChatResponse
        api_response = ChatResponse(**response).model_dump()
        self.assertEqual(api_response["rag_trace"]["tool_calls"][0]["name"], "get_order")

    def test_stream_executes_tools_and_emits_trace(self):
        async def collect():
            return [event async for event in self.chat.chat_with_agent_stream("查ORD10001", "alice", "s2")]
        with patch.object(self.chat, "prepare_answer", side_effect=self.route), patch.object(
            self.chat, "model", tool_model(),
        ):
            events = asyncio.run(collect())
        payloads = [json.loads(e[6:]) for e in events if not e.startswith("data: [DONE]")]
        self.assertFalse(any(e["type"] == "error" for e in payloads))
        trace = next(e["rag_trace"] for e in payloads if e["type"] == "trace")
        self.assertEqual(trace["tool_calls"][0]["name"], "get_order")
        self.assertTrue(trace["tool_calls"][0]["success"])
        self.assertTrue(any("299" in e.get("content", "") for e in payloads))

    def test_no_tool_call_cannot_claim_query_completed(self):
        with patch.object(self.chat, "prepare_answer", side_effect=self.route), patch.object(
            self.chat, "model", ToolModel(responses=[AIMessage(content="已经退款")]),
        ):
            response = self.chat.chat_with_agent("查退款", "alice", "s3")
        self.assertIn("尚未执行", response["response"])
        self.assertFalse(response["rag_trace"]["tool_used"])


if __name__ == "__main__":
    unittest.main()
