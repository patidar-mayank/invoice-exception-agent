from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


ReasonCode = Literal[
    "CLEAN_MATCH", "QTY_SHORT", "PRICE_VARIANCE", "GST_MISMATCH",
    "DUPLICATE", "BANK_CHANGE_RISK", "VENDOR_BLOCKED", "MISSING_GRN", "UNKNOWN_PO",
]
Decision = Literal["pay", "hold", "escalate"]
SpecialistName = Literal[
    "po_match",
    "policy_agreement_tax",
    "duplicate_context",
    "price_agreement",
]


class RoutingPlan(BaseModel):
    selected_specialists: list[SpecialistName]
    rationale: str


class SpecialistFinding(BaseModel):
    specialist: str
    inconclusive: bool = False
    reasons: list[ReasonCode] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    lines: list[dict] = Field(default_factory=list)
    evidence: dict = Field(default_factory=dict)
    validation_status: str = "valid"
    attempt: int = 1


class SpecialistState(TypedDict, total=False):
    case_id: str
    invoice_id: str
    agent_name: str
    attempt: int = 0
    finding: Optional[SpecialistFinding]
    tool_results: list[dict]
    validation_error: Optional[str]
    messages: Annotated[list[AnyMessage], add_messages]
    candidate: Optional[SpecialistFinding]
    tool_rounds: int
    tool_calls_made: list[str]
    routing_context: dict
    plan: Optional[RoutingPlan]
    invoked_specialists: list[str]
    specialist_index: int
    inconclusive: bool


class OrchestratorState(TypedDict, total=False):
    case_id: str
    invoice_id: str
    plan: list[SpecialistName]
    routing_context: dict
    routing_rationale: str
    findings: dict[str, SpecialistFinding]
    result: Optional["DecisionResult"]
    trace_id: str
    invoked_specialists: list[str]


class DecisionResult(BaseModel):
    case_id: str
    decision: Decision
    reason_code: ReasonCode
    amount: Optional[float]
    citations: list[str]
    needs_human: bool
    trace_id: str
    other_reasons: list[ReasonCode] = Field(default_factory=list)
    lines: list[dict] = Field(default_factory=list)
    approval_status: Literal["not_requested", "pending", "not_required"] = "not_requested"
    approval_required: bool
    invoked_specialists: list[str] = Field(default_factory=list)
    inconclusive_specialists: list[str] = Field(default_factory=list)
