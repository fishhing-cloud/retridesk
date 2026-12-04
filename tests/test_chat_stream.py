"""Offline regression tests for concurrent chat streams."""

import asyncio
from contextlib import aclosing
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessageChunk
from starlette.requests import ClientDisconnect

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))
from schemas import ChatRequest
from tools import emit_rag_step


class ChatStreamTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_stream_agent_test", BACKEND / "agent.py")
        cls.chat = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: cls.chat}), patch(
            "langchain.chat_models.init_chat_model", return_value=Mock(),
        ), patch("langchain.agents.create_agent", return_value=Mock()):
            spec.loader.exec_module(cls.chat)

        # Load the real API without starting document or Milvus services.
        spec = importlib.util.spec_from_file_location("_stream_api_test", BACKEND / "api.py")
        cls.api = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "agent": cls.chat,
            "document_loader": Mock(),
            "parent_chunk_store": Mock(),
            "milvus_writer": Mock(),
            "milvus_client": Mock(),
            "embedding": Mock(),
        }):
            spec.loader.exec_module(cls.api)

    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        storage = self.chat.ConversationStorage(str(Path(tmp) / "history.json"))
        self.enterContext(patch.object(self.chat, "storage", storage))
        self.enterContext(patch.object(
            self.chat, "build_conversation_context", side_effect=lambda messages, metadata, model: (messages, metadata),
        ))

    async def test_overlapping_streams_only_receive_their_own_steps(self):
        b_started = Event()
        a_finished = Event()

        def prepare(messages):
            question = messages[-1].content
            emit_rag_step("", "开始检索", question)
            if question == "A":
                if not b_started.wait(5):
                    raise TimeoutError("B did not start")
            else:
                b_started.set()
                if not a_finished.wait(5):
                    raise TimeoutError("A did not finish")
            emit_rag_step("", "检索完成", question)
            return messages, f"回答 {question}", {"strategy": "SINGLE"}

        async def collect_pair():
            async with aclosing(self.chat.chat_with_agent_stream("A", "alice", "order")) as a, aclosing(
                self.chat.chat_with_agent_stream("B", "bob", "order"),
            ) as b:
                first_a = await anext(a)
                first_b = await anext(b)
                try:
                    events_a = [first_a, *[event async for event in a]]
                finally:
                    a_finished.set()
                return events_a, [first_b, *[event async for event in b]]

        with patch.object(self.chat, "prepare_answer", side_effect=prepare):
            results = await asyncio.wait_for(collect_pair(), timeout=10)

        for question, events in zip(("A", "B"), results, strict=True):
            with self.subTest(question=question):
                self.assertEqual(events[-1], "data: [DONE]\n\n")
                payloads = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
                self.assertEqual([event["type"] for event in payloads], ["rag_step", "rag_step", "content", "trace"])
                self.assertEqual([event["step"]["detail"] for event in payloads[:2]], [question, question])
                self.assertEqual(payloads[2]["content"], f"回答 {question}")

    async def test_disconnect_while_sending_closes_the_chat_worker(self):
        generation_closed = asyncio.Event()

        async def generate(messages):
            try:
                yield AIMessageChunk(content="生成到一半")
                await asyncio.Event().wait()
            finally:
                generation_closed.set()

        async def send(event):
            if event["type"] == "http.response.body":
                self.assertIn(b'"type": "content"', event["body"])
                raise OSError("client connection closed")

        with patch.object(self.chat, "prepare_answer", return_value=([], None, {"strategy": "DIRECT"})), patch.object(
            self.chat, "model", Mock(astream=generate),
        ):
            response = await self.api.chat_stream_endpoint(ChatRequest(message="你好", user_id="alice", session_id="one"))
            scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
            with self.assertRaises(ClientDisconnect):
                await asyncio.wait_for(response(scope, Mock(), send), timeout=5)

        self.assertTrue(generation_closed.is_set())
        self.assertEqual(self.chat.storage.load("alice", "one"), [])
