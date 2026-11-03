"""Offline provider-contract tests; do not load embeddings or contact Milvus."""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_openai import ChatOpenAI
from pydantic import ValidationError


def load_pipeline():
    retrieval = ModuleType("rag_utils")
    for name in (
        "retrieve_documents",
        "step_back_expand",
        "generate_hypothetical_document",
        "dedupe_documents",
        "retrieval_trace_fields",
        "merge_retrieval_trace",
    ):
        setattr(retrieval, name, Mock(return_value="hypothetical evidence"))
    tools = ModuleType("tools")
    tools.emit_rag_step = Mock()
    path = Path(__file__).resolve().parents[1] / "backend" / "rag_pipeline.py"
    spec = importlib.util.spec_from_file_location("_rag_pipeline_contract_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module, "rag_utils": retrieval, "tools": tools}):
        spec.loader.exec_module(module)
    return module


class StructuredOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_pipeline()

    def make_model(self, output):
        def handle(request):
            payload = json.loads(request.content)
            # Simulate a provider that accepts JSON Output but rejects JSON Schema.
            if payload.get("response_format") != {"type": "json_object"}:
                return httpx.Response(400, json={"error": {"message": "unsupported response format"}})
            prompt = " ".join(message.get("content", "") for message in payload["messages"])
            self.assertIn("json", prompt.lower())
            self.assertNotIn("tool_choice", payload)
            return httpx.Response(200, json={
                "id": "offline-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "offline-model",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(output)},
                    "finish_reason": "stop",
                }],
            })

        client = httpx.Client(transport=httpx.MockTransport(handle))
        self.addCleanup(client.close)
        return ChatOpenAI(
            model="offline-model",
            api_key="offline-test",
            base_url="https://provider.invalid/v1",
            http_client=client,
            max_retries=0,
        )

    def test_relevant_evidence_routes_to_answer(self):
        model = self.make_model({"binary_score": "yes"})
        with patch.object(self.pipeline, "_get_grader_model", return_value=model):
            result = self.pipeline.grade_documents_node({"question": "Capital?", "context": "Paris."})
        self.assertEqual(result["route"], "generate_answer")
        self.assertFalse(result["rag_trace"]["rewrite_needed"])

    def test_irrelevant_evidence_routes_to_rewrite(self):
        model = self.make_model({"binary_score": "no"})
        with patch.object(self.pipeline, "_get_grader_model", return_value=model):
            result = self.pipeline.grade_documents_node({"question": "Capital?", "context": "Weather."})
        self.assertEqual(result["route"], "rewrite_question")

    def test_rewrite_uses_parsed_strategy(self):
        model = self.make_model({"strategy": "hyde"})
        with patch.object(self.pipeline, "_get_router_model", return_value=model):
            result = self.pipeline.rewrite_question_node({"question": "What is RAG?"})
        self.assertEqual(result["expansion_type"], "hyde")
        self.assertEqual(result["hypothetical_doc"], "hypothetical evidence")

    def test_invalid_relevance_label_is_rejected(self):
        model = self.make_model({"binary_score": "maybe"})
        with patch.object(self.pipeline, "_get_grader_model", return_value=model):
            with self.assertRaises((ValidationError, ValueError)):
                self.pipeline.grade_documents_node({"question": "Capital?", "context": "Paris."})


if __name__ == "__main__":
    unittest.main()
