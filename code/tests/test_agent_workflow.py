import json
import re
import sys
import types
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app.agents import orchestrator, specialists
from app.agents.specialists import (
    REASON_SCOPES,
    _agreement_verify,
    _duplicate_verify,
    _po_verify,
    _policy_verify,
)
from app.schemas import RoutingPlan


VERIFIERS = {
    "po_match": _po_verify,
    "policy_agreement_tax": _policy_verify,
    "duplicate_context": _duplicate_verify,
    "price_agreement": _agreement_verify,
}


def _json_after(text: str, marker: str) -> dict:
    start = text.index(marker) + len(marker)
    value, _ = json.JSONDecoder().raw_decode(text[start:].lstrip())
    return value


class FakeProvider:
    planner_calls = 0
    finding_calls: dict[str, int] = {}
    invalid_plan_once = False
    invalid_po_once = False

    @classmethod
    def reset(cls) -> None:
        cls.planner_calls = 0
        cls.finding_calls = {}
        cls.invalid_plan_once = False
        cls.invalid_po_once = False


class FakeStructuredModel:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        if self.schema is RoutingPlan:
            FakeProvider.planner_calls += 1
            if FakeProvider.invalid_plan_once and FakeProvider.planner_calls == 1:
                return {
                    "selected_specialists": ["not_a_specialist"],
                    "rationale": "Deliberately invalid test response.",
                }
            context = _json_after(messages[-1].content, "Tool-verified routing facts: ")
            specialists_to_run = ["po_match", "policy_agreement_tax", "duplicate_context"]
            if context.get("has_signed_agreement"):
                specialists_to_run.append("price_agreement")
            return {
                "selected_specialists": specialists_to_run,
                "rationale": "Route based on tool-verified invoice context.",
            }

        system = messages[0].content
        specialist_name = next(
            name for name in VERIFIERS if f"You are the {name} specialist" in system
        )
        if not all(reason in system for reason in REASON_SCOPES[specialist_name]):
            raise AssertionError(f"Missing allowed reason codes in {specialist_name} prompt")
        if "flat list of exact ID string values" not in system:
            raise AssertionError(f"Missing citation format guidance in {specialist_name} prompt")
        FakeProvider.finding_calls[specialist_name] = FakeProvider.finding_calls.get(specialist_name, 0) + 1
        text = messages[-1].content
        payload = _json_after(text, "authorized tool evidence: ")
        invoice_id = payload["invoice"]["invoice_id"]
        expected = VERIFIERS[specialist_name]({"invoice_id": invoice_id}, payload)
        if (
            FakeProvider.invalid_po_once
            and specialist_name == "po_match"
            and FakeProvider.finding_calls[specialist_name] == 1
        ):
            expected["reasons"] = ["GST_MISMATCH"]
        return expected


class FakeBoundModel:
    def __init__(self, tools):
        self.tools = tools

    def invoke(self, messages):
        text = " ".join(str(message.content) for message in messages)
        invoice_id = re.search(r"invoice (INV-\d+)", text).group(1)
        tool = self.tools[0]
        return AIMessage(
            content="",
            tool_calls=[{
                "name": tool.name,
                "args": {"invoice_id": invoice_id},
                "id": f"test-tool-call-{invoice_id}",
            }],
        )


class FakeChatGroq:
    def __init__(self, **_kwargs):
        self.model = _kwargs.get("model")

    def bind_tools(self, tools):
        return FakeBoundModel(tools)

    def with_structured_output(self, schema):
        return FakeStructuredModel(schema)


class AgentWorkflowTests(unittest.TestCase):
    def setUp(self):
        FakeProvider.reset()
        self.enterContext(patch.dict(
            sys.modules,
            {"langchain_groq": types.SimpleNamespace(ChatGroq=FakeChatGroq)},
        ))
        self.enterContext(patch.object(orchestrator, "GROQ_API_KEY", "local-test-key"))
        self.enterContext(patch.object(specialists, "GROQ_API_KEY", "local-test-key"))

    def test_planner_routes_signed_agreement_invoice_differently(self):
        clean = orchestrator.run_orchestrator("UNIT-CLEAN", "INV-21834")
        agreement = orchestrator.run_orchestrator("UNIT-AGREEMENT", "INV-24074")

        self.assertNotIn("price_agreement", clean["invoked_specialists"])
        self.assertIn("price_agreement", agreement["invoked_specialists"])
        self.assertEqual(clean["decision"], "pay")
        self.assertEqual(agreement["decision"], "pay")
        for name in ("po_match", "policy_agreement_tax", "duplicate_context"):
            self.assertEqual(FakeProvider.finding_calls[name], 2)
        self.assertEqual(FakeProvider.finding_calls["price_agreement"], 1)

    def test_invalid_plan_and_finding_are_retried_before_decision(self):
        FakeProvider.invalid_plan_once = True
        FakeProvider.invalid_po_once = True

        result = orchestrator.run_orchestrator("UNIT-RETRY", "INV-20041")

        self.assertEqual(FakeProvider.planner_calls, 2)
        self.assertEqual(FakeProvider.finding_calls["po_match"], 2)
        self.assertEqual(result["decision"], "hold")
        self.assertEqual(result["reason_code"], "QTY_SHORT")
        self.assertEqual(FakeProvider.finding_calls["policy_agreement_tax"], 1)
        self.assertEqual(FakeProvider.finding_calls["duplicate_context"], 1)
        self.assertEqual(result["invoked_specialists"][:3], [
            "po_match", "policy_agreement_tax", "duplicate_context",
        ])


if __name__ == "__main__":
    unittest.main()
