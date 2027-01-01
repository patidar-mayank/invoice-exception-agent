import json
import time
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from ..config import GROQ_API_KEY, ORCHESTRATOR_MODEL
from ..decision_engine import run_decision_engine
from ..logging_utils import log_model_call
from ..schemas import OrchestratorState, RoutingPlan, SpecialistFinding
from ..tools.business_tools import get_invoice_routing_context
from .specialists import (
    build_duplicate_specialist,
    build_po_match_specialist,
    build_policy_specialist,
    build_price_agreement_specialist,
)


SPECIALIST_NAMES = (
    "po_match",
    "policy_agreement_tax",
    "duplicate_context",
    "price_agreement",
)
MANDATORY_SPECIALISTS = ("po_match", "policy_agreement_tax", "duplicate_context")
MAX_PLAN_ATTEMPTS = 3


def _preflight(invoice_id: str) -> dict:
    call = AIMessage(
        content="Retrieve minimal invoice routing facts.",
        tool_calls=[{
            "name": get_invoice_routing_context.name,
            "args": {"invoice_id": invoice_id},
            "id": f"routing-preflight-{invoice_id}",
        }],
    )
    result = ToolNode([get_invoice_routing_context]).invoke({"messages": [call]})
    for message in reversed(result.get("messages", [])):
        if isinstance(message, ToolMessage):
            payload = json.loads(message.content)
            if isinstance(payload, dict):
                return payload
    raise RuntimeError(f"Routing preflight returned no data for invoice {invoice_id}")


def _fallback_plan(context: dict) -> RoutingPlan:
    names = list(MANDATORY_SPECIALISTS)
    if context.get("has_signed_agreement"):
        names.append("price_agreement")
    return RoutingPlan(
        selected_specialists=names,
        rationale="Safe routing fallback from tool-verified invoice and vendor context.",
    )


def _validate_plan(plan: RoutingPlan, context: dict) -> RoutingPlan:
    selected = plan.selected_specialists
    if len(selected) != len(set(selected)):
        raise ValueError("selected_specialists must not contain duplicates")
    missing = set(MANDATORY_SPECIALISTS) - set(selected)
    if missing:
        raise ValueError(f"mandatory specialists omitted: {sorted(missing)}")
    if context.get("has_signed_agreement") and "price_agreement" not in selected:
        raise ValueError(
            "price_agreement is required because the vendor has a signed price agreement"
        )
    if not context.get("has_signed_agreement") and "price_agreement" in selected:
        raise ValueError("price_agreement should be skipped because no signed agreement exists")
    return plan


def _invoke_model_for_plan(
    case_id: str,
    invoice_id: str,
    routing_context: dict,
) -> RoutingPlan:
    if not GROQ_API_KEY:
        plan = _fallback_plan(routing_context)
        log_model_call(
            case_id=case_id,
            agent_name="orchestrator",
            model_name=ORCHESTRATOR_MODEL,
            messages=[],
            retry_attempt=1,
            validation_status="skipped_no_api_key_deterministic_route",
            output_summary=json.dumps(plan.model_dump(), ensure_ascii=False),
            latency_ms=0,
            tool_calls=["get_invoice_routing_context"],
        )
        return plan

    from langchain_groq import ChatGroq

    model = ChatGroq(model=ORCHESTRATOR_MODEL, api_key=GROQ_API_KEY)
    validation_error = None
    for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):
        messages = [
            SystemMessage(content=(
                "You are the invoice AP orchestrator. Select the specialists that should investigate "
                "this invoice. The required specialists are po_match, policy_agreement_tax, and "
                "duplicate_context. Add price_agreement when a signed agreement exists; omit it "
                "otherwise. Never make the final payment decision. Output only a RoutingPlan."
            )),
            HumanMessage(content=(
                f"Invoice {invoice_id}, case {case_id}. Tool-verified routing facts: "
                f"{json.dumps(routing_context, ensure_ascii=False)}"
                + (f"\nCorrect this validation error: {validation_error}" if validation_error else "")
            )),
        ]
        started = time.perf_counter()
        try:
            response = model.with_structured_output(RoutingPlan).invoke(messages)
            latency = round((time.perf_counter() - started) * 1000)
            plan = RoutingPlan.model_validate(response)
            plan = _validate_plan(plan, routing_context)
            log_model_call(
                case_id=case_id,
                agent_name="orchestrator",
                model_name=ORCHESTRATOR_MODEL,
                messages=messages,
                retry_attempt=attempt,
                validation_status="validated_plan",
                output_summary=json.dumps(plan.model_dump(), ensure_ascii=False),
                latency_ms=latency,
                tool_calls=["get_invoice_routing_context"],
            )
            return plan
        except (ValidationError, OutputParserException, ValueError, TypeError) as error:
            latency = round((time.perf_counter() - started) * 1000)
            validation_error = str(error)
            log_model_call(
                case_id=case_id,
                agent_name="orchestrator",
                model_name=ORCHESTRATOR_MODEL,
                messages=messages,
                retry_attempt=attempt,
                validation_status="invalid_plan_retry" if attempt < MAX_PLAN_ATTEMPTS else "invalid_plan_exhausted",
                output_summary="Routing plan rejected",
                latency_ms=latency,
                error=validation_error,
                tool_calls=["get_invoice_routing_context"],
            )
        except Exception as error:
            latency = round((time.perf_counter() - started) * 1000)
            log_model_call(
                case_id=case_id,
                agent_name="orchestrator",
                model_name=ORCHESTRATOR_MODEL,
                messages=messages,
                retry_attempt=attempt,
                validation_status="model_error",
                output_summary="Routing model failed; safe tool-based route used",
                latency_ms=latency,
                error=str(error),
                tool_calls=["get_invoice_routing_context"],
            )
            return _fallback_plan(routing_context)

    fallback = _fallback_plan(routing_context)
    log_model_call(
        case_id=case_id,
        agent_name="orchestrator",
        model_name=ORCHESTRATOR_MODEL,
        messages=[],
        retry_attempt=MAX_PLAN_ATTEMPTS,
        validation_status="fallback_after_plan_retries",
        output_summary=json.dumps(fallback.model_dump(), ensure_ascii=False),
        latency_ms=0,
        error=validation_error,
    )
    return fallback


def build_orchestrator():
    graph = StateGraph(OrchestratorState)

    def preflight(state: OrchestratorState) -> dict:
        return {"routing_context": _preflight(state["invoice_id"])}

    def plan(state: OrchestratorState) -> dict:
        routing_plan = _invoke_model_for_plan(
            state["case_id"], state["invoice_id"], state["routing_context"]
        )
        log_model_call(
            case_id=state["case_id"],
            agent_name="orchestrator",
            model_name=ORCHESTRATOR_MODEL,
            messages=[],
            retry_attempt=0,
            validation_status="dispatch_plan",
            output_summary=json.dumps(routing_plan.model_dump(), ensure_ascii=False),
            latency_ms=0,
        )
        return {
            "plan": routing_plan.selected_specialists,
            "routing_rationale": routing_plan.rationale,
            "findings": {},
            "invoked_specialists": [],
        }

    def dispatch(state: OrchestratorState) -> str:
        completed = set(state.get("invoked_specialists", []))
        for specialist in state["plan"]:
            if specialist not in completed:
                return specialist
        return "decide"

    def make_specialist_node(name: str, builder):
        def run(state: OrchestratorState) -> dict:
            subgraph = builder(state.get("routing_context", {}))
            result = subgraph.invoke({
                "case_id": state["case_id"],
                "invoice_id": state["invoice_id"],
                "agent_name": name,
                "attempt": 1,
                "finding": None,
                "candidate": None,
                "tool_results": [],
                "validation_error": None,
                "messages": [],
                "tool_rounds": 0,
                "tool_calls_made": [],
                "routing_context": state.get("routing_context", {}),
            })
            findings = dict(state.get("findings", {}))
            finding = result.get("finding")
            if finding is not None:
                findings[name] = SpecialistFinding.model_validate(finding)
            completed = list(state.get("invoked_specialists", []))
            if name not in completed:
                completed.append(name)
            return {"findings": findings, "invoked_specialists": completed}
        return run

    def decide(state: OrchestratorState) -> dict:
        result = run_decision_engine(
            case_id=state["case_id"],
            invoice_id=state["invoice_id"],
            trace_id=state["trace_id"],
            findings=state.get("findings", {}),
        )
        result.invoked_specialists = state.get("invoked_specialists", [])
        return {"result": result}

    def dispatch_node(state: OrchestratorState) -> dict:
        return {"invoked_specialists": state.get("invoked_specialists", [])}

    graph.add_node("preflight", preflight)
    graph.add_node("plan", plan)
    graph.add_node("dispatch", dispatch_node)
    graph.add_node("po_match", make_specialist_node("po_match", build_po_match_specialist))
    graph.add_node(
        "policy_agreement_tax",
        make_specialist_node("policy_agreement_tax", build_policy_specialist),
    )
    graph.add_node(
        "duplicate_context",
        make_specialist_node("duplicate_context", build_duplicate_specialist),
    )
    graph.add_node("price_agreement", make_specialist_node("price_agreement", build_price_agreement_specialist))
    graph.add_node("decide", decide)

    graph.set_entry_point("preflight")
    graph.add_edge("preflight", "plan")
    graph.add_edge("plan", "dispatch")
    graph.add_conditional_edges(
        "dispatch",
        dispatch,
        {**{name: name for name in SPECIALIST_NAMES}, "decide": "decide"},
    )
    for specialist in SPECIALIST_NAMES:
        graph.add_edge(specialist, "dispatch")
    graph.add_edge("decide", END)
    return graph.compile()


def run_orchestrator(case_id: str, invoice_id: str) -> dict:
    trace_id = f"trace-{uuid.uuid4().hex}"
    graph = build_orchestrator()
    result = graph.invoke({
        "case_id": case_id,
        "invoice_id": invoice_id,
        "trace_id": trace_id,
        "plan": [],
        "routing_context": {},
        "routing_rationale": "",
        "findings": {},
        "invoked_specialists": [],
    })
    decision = result.get("result")
    if hasattr(decision, "model_dump"):
        return decision.model_dump()
    if isinstance(decision, dict):
        return decision
    raise RuntimeError("Orchestrator graph returned no decision")
