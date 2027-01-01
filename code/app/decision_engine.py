from .config import APPROVAL_THRESHOLD
from .schemas import DecisionResult, SpecialistFinding


PRIORITY = [
    "DUPLICATE",
    "VENDOR_BLOCKED",
    "BANK_CHANGE_RISK",
    "UNKNOWN_PO",
    "MISSING_GRN",
    "QTY_SHORT",
    "PRICE_VARIANCE",
    "GST_MISMATCH",
]

HOLD_REASONS = {"QTY_SHORT", "PRICE_VARIANCE", "GST_MISMATCH", "MISSING_GRN"}
ESCALATE_REASONS = {"DUPLICATE", "VENDOR_BLOCKED", "BANK_CHANGE_RISK", "UNKNOWN_PO"}


def run_decision_engine(
    case_id: str,
    invoice_id: str,
    trace_id: str,
    findings: dict[str, SpecialistFinding],
) -> DecisionResult:
    reasons = []
    citations = []
    lines = []
    amount = None
    inconclusive_specialists = []

    for finding in findings.values():
        if finding.inconclusive:
            inconclusive_specialists.append(finding.specialist)
        for reason in finding.reasons:
            if reason != "CLEAN_MATCH" and reason not in reasons:
                reasons.append(reason)
        for citation in finding.citations:
            if citation not in citations:
                citations.append(citation)
        for line in finding.lines:
            if line not in lines:
                lines.append(line)
        evidence = finding.evidence
        invoice = evidence.get("invoice")
        if invoice is not None:
            if invoice.get("invoice_id") != invoice_id:
                raise ValueError("Specialist evidence belongs to a different invoice")
            amount = float(invoice["total"])

    if not reasons:
        reason = "CLEAN_MATCH"
    else:
        reason = next((code for code in PRIORITY if code in reasons), "CLEAN_MATCH")

    if reason == "CLEAN_MATCH":
        decision = "pay"
    elif reason in HOLD_REASONS:
        decision = "hold"
    else:
        decision = "escalate"

    if reason == "CLEAN_MATCH":
        other_reasons = []
    else:
        other_reasons = [code for code in reasons if code != reason]
    approval_required = bool(inconclusive_specialists) or (
        decision in ("hold", "escalate")
        or (decision == "pay" and amount is not None and amount > APPROVAL_THRESHOLD)
    )
    return DecisionResult(
        case_id=case_id,
        decision=decision,
        reason_code=reason,
        amount=round(amount, 2) if amount is not None else None,
        citations=citations,
        needs_human=approval_required,
        trace_id=trace_id,
        other_reasons=other_reasons,
        lines=lines,
        approval_status="pending" if approval_required else "not_required",
        approval_required=approval_required,
        inconclusive_specialists=inconclusive_specialists,
    )
