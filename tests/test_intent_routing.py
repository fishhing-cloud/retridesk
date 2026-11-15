import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage

from backend import intent_router
from evals.runner import score_e2e, summarize_task


class IntentRouterTests(unittest.TestCase):
    def test_semantic_candidate_is_reference_not_a_forced_route(self):
        messages = [HumanMessage(content="我想知道退货规则")]
        example = {"id": "tool-example", "strategy": "TOOL", "query": "查我的退货进度"}
        model = Mock()
        invoke = model.with_structured_output.return_value.invoke
        invoke.return_value = intent_router.RequestRoute(strategy="SINGLE")

        with patch.object(intent_router, "semantic_examples", return_value=[(example, 0.8)]):
            route, trace = intent_router.classify_intent(model, messages)

        self.assertEqual(route.strategy, "SINGLE")
        self.assertEqual(trace["candidates"][0]["example_id"], "tool-example")
        self.assertIn("查我的退货进度", invoke.call_args.args[0][0].content)
        self.assertIn("我想知道退货规则", invoke.call_args.args[0][1].content)

    def test_embedding_error_is_reported_without_unassisted_classification(self):
        model = Mock()
        with patch.object(intent_router, "semantic_examples", side_effect=RuntimeError("embedding failed")):
            with self.assertRaisesRegex(RuntimeError, "embedding failed"):
                intent_router.classify_intent(model, [HumanMessage(content="早安")])
        model.with_structured_output.assert_not_called()


class GatedE2ETests(unittest.TestCase):
    def test_misroute_is_recorded_before_dispatch_and_judgment(self):
        dispatch = Mock()
        judge = Mock()

        def chat(query, user, session, *, route_observer):
            route_observer({"strategy": "TOOL", "routing": {"method": "semantic"}})
            dispatch()

        agent = Mock()
        agent.chat_with_agent.side_effect = chat
        row = score_e2e({"id": "t1", "history": [], "query": "退款政策是什么",
                         "expected_route": "SINGLE"}, judge, agent)
        self.assertEqual(row["strategy"], "TOOL")
        self.assertFalse(row["intent_correct"])
        self.assertEqual(row["skipped_answer_reason"], "wrong_intent")
        dispatch.assert_not_called()
        judge.invoke.assert_not_called()

    def test_joint_and_conditional_rates_include_execution_failures(self):
        rows = [
            {"expected_route": "TOOL", "strategy": "TOOL", "intent_correct": True,
             "answer_pass": True, "tool_pass": True},
            {"expected_route": "TOOL", "strategy": "TOOL", "intent_correct": True,
             "answer_pass": True, "tool_pass": False},
            {"expected_route": "SINGLE", "strategy": "SINGLE", "intent_correct": True,
             "error": "RuntimeError"},
            {"expected_route": "SINGLE", "strategy": "MULTI", "intent_correct": False,
             "skipped_answer_reason": "wrong_intent"},
        ]
        summary = summarize_task(rows, "e2e", ())
        self.assertEqual(summary["intent_accuracy"], 3 / 4)
        self.assertEqual(summary["pass_given_correct_intent"], 1 / 3)
        self.assertEqual(summary["joint_pass_rate"], 1 / 4)
        self.assertEqual(summary["joint_pass_count"], 1)
