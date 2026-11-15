"""Offline rolling memory and full-archive preservation tests."""

import importlib.util
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))
import intent_router
from conversation_context import build_conversation_context, ContextUpdate, ConversationFacts


def history(turns):
    result = []
    for i in range(turns):
        result.extend([HumanMessage(content=f"问题{i}"), AIMessage(content=f"回答{i}")])
    return result


class ContextTests(unittest.TestCase):
    def model(self, summary="旧摘要", **facts):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = ContextUpdate(
            summary=summary, facts=ConversationFacts(**facts),
        )
        return model

    def payload(self, model):
        return json.loads(model.with_structured_output.return_value.invoke.call_args.args[0][1].content)

    def test_five_previous_turns_and_current_question(self):
        original = history(8) + [HumanMessage(content="它能退吗")]
        before = list(original)
        model = self.model(order_id="ORD10002", product="定制马克杯")
        context, metadata = build_conversation_context(original, {}, model)
        self.assertEqual(len(context), 12)  # background + ten historical messages + current question
        self.assertEqual(context[1].content, "问题3")
        self.assertEqual(context[-1].content, "它能退吗")
        self.assertIn("ORD10002", context[0].content)
        self.assertIn("旧摘要", context[0].content)
        self.assertEqual(metadata["context_memory"]["summarized_messages"], 6)
        self.assertEqual(original, before)

    def test_incremental_summary_uses_previous_summary_and_only_new_older_messages(self):
        messages = history(8) + [HumanMessage(content="当前问题")]
        _, metadata = build_conversation_context(messages, {}, self.model(summary="第一份摘要"))
        messages.extend([AIMessage(content="当前回答"), HumanMessage(content="下一问")])
        model = self.model(summary="第二份摘要")
        _, updated = build_conversation_context(messages, metadata, model)
        payload = self.payload(model)
        self.assertEqual(payload["previous_summary"], "第一份摘要")
        self.assertEqual([m["text"] for m in payload["new_older_messages"]], ["问题3", "回答3"])
        self.assertEqual(updated["context_memory"]["summarized_messages"], 8)

    def test_order_switch_clears_stale_facts_even_when_summary_service_fails(self):
        previous = {"context_memory": {"summary": "用户之前问马克杯", "summarized_messages": 0,
            "facts": {"order_id": "ORD10002", "product": "马克杯", "user_request": "退货", "pending": ["照片"]}}}
        model = Mock()
        model.with_structured_output.side_effect = RuntimeError("unavailable")
        context, metadata = build_conversation_context([HumanMessage(content="换成查 ORD10001")], previous, model)
        facts = metadata["context_memory"]["facts"]
        self.assertEqual(facts["order_id"], "ORD10001")
        self.assertEqual(facts["product"], "")
        self.assertEqual(facts["pending"], [])
        self.assertEqual(metadata["context_memory"]["summary"], "用户之前问马克杯")
        self.assertTrue(metadata["context_memory"]["update_failed"])

    def test_failed_summary_does_not_advance_cursor_and_retries(self):
        messages = history(7) + [HumanMessage(content="继续")]
        model = Mock()
        model.with_structured_output.side_effect = RuntimeError("unavailable")
        _, metadata = build_conversation_context(messages, {}, model)
        self.assertEqual(metadata["context_memory"]["summarized_messages"], 0)
        retry = self.model()
        _, metadata = build_conversation_context(messages, metadata, retry)
        self.assertEqual(len(self.payload(retry)["new_older_messages"]), 4)
        self.assertEqual(metadata["context_memory"]["summarized_messages"], 4)

    def test_no_old_messages_does_not_create_fictitious_summary(self):
        _, metadata = build_conversation_context([HumanMessage(content="查ORD10001")], {}, self.model())
        self.assertEqual(metadata["context_memory"]["summary"], "")


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_memory_agent_test", BACKEND / "agent.py")
        cls.chat = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: cls.chat}), patch(
            "langchain.chat_models.init_chat_model", return_value=Mock(),
        ), patch("langchain.agents.create_agent", return_value=Mock()):
            spec.loader.exec_module(cls.chat)

    def test_sync_preserves_full_history_timestamps_and_old_traces(self):
        with TemporaryDirectory() as tmp:
            storage = self.chat.ConversationStorage(str(Path(tmp) / "history.json"))
            original = history(8)
            extras = [None] * len(original)
            extras[1] = {"rag_trace": {"tool_used": False, "tool_name": "", "query": "original"}}
            storage.save("alice", "one", original, metadata={"other_setting": True}, extra_message_data=extras)
            before = storage._load()["alice"]["one"]["messages"]
            model = Mock()
            model.with_structured_output.return_value.invoke.return_value = ContextUpdate(summary="旧对话摘要")
            with patch.object(self.chat, "storage", storage), patch.object(self.chat, "model", model), patch.object(
                self.chat, "prepare_answer", return_value=([], "新回答", {"strategy": "DIRECT", "tool_used": False, "tool_name": ""}),
            ) as prepare:
                self.chat.chat_with_agent("新问题", "alice", "one")
            saved = storage._load()["alice"]["one"]
            self.assertEqual(len(saved["messages"]), 18)
            self.assertEqual(saved["messages"][:16], before)
            self.assertEqual(len(prepare.call_args.args[0]), 12)
            self.assertEqual(saved["metadata"]["context_memory"]["summary"], "旧对话摘要")
            self.assertTrue(saved["metadata"]["other_setting"])
            self.assertEqual(storage.get_metadata("bob", "one"), {})
            self.assertEqual(storage.get_metadata("alice", "two"), {})

    def test_router_gets_background_despite_recent_window(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = self.chat.RequestRoute(strategy="TOOL")
        context, _ = build_conversation_context(history(7) + [HumanMessage(content="查它")], {}, ContextTests().model(order_id="ORD10001"))
        with patch.object(self.chat, "model", model), patch.object(intent_router, "semantic_examples", return_value=[]):
            self.chat.prepare_answer(context)
        payload = json.loads(model.with_structured_output.return_value.invoke.call_args.args[0][1].content)
        self.assertIn("ORD10001", payload[0]["text"])
        self.assertEqual(payload[-1]["text"], "查它")

    def test_stream_saves_full_archive_and_memory_before_done(self):
        with TemporaryDirectory() as tmp:
            storage = self.chat.ConversationStorage(str(Path(tmp) / "history.json"))
            storage.save("alice", "one", history(8))
            model = ContextTests().model(summary="流式摘要", order_id="ORD10001")

            async def consume():
                stream = self.chat.chat_with_agent_stream("查它", "alice", "one")
                async for event in stream:
                    if event.startswith("data: [DONE]"):
                        # Browsers may stop consuming immediately at DONE.
                        saved = storage._load()["alice"]["one"]
                        self.assertEqual(len(saved["messages"]), 18)
                        self.assertEqual(saved["metadata"]["context_memory"]["summary"], "流式摘要")
                        break
                await stream.aclose()

            with patch.object(self.chat, "storage", storage), patch.object(self.chat, "model", model), patch.object(
                self.chat, "prepare_answer", return_value=([], "新回答", {"strategy": "DIRECT", "tool_used": False, "tool_name": ""}),
            ) as prepare:
                asyncio.run(consume())
            self.assertIn("ORD10001", prepare.call_args.args[0][0].content)


if __name__ == "__main__":
    unittest.main()
