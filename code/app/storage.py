import json
from datetime import datetime, timezone
from pathlib import Path


def _code_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def save_decision(result: dict) -> None:
    mock = _code_dir() / "mock_system"
    mock.mkdir(parents=True, exist_ok=True)
    record = {
        "invoice_id": result["trace_id"].replace("trace-", "").split("-", 1)[0],
        "status": result["decision"],
        "reason": result["reason_code"],
        "time": datetime.now(timezone.utc).isoformat(),
    }
    # The invoice ID is not derivable from trace_id; add it explicitly below when calling storage.
    erp = mock / "erp_payment_status.jsonl"
    with erp.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_decision_artifacts(result: dict, invoice_id: str) -> None:
    mock = _code_dir() / "mock_system"
    mock.mkdir(parents=True, exist_ok=True)
    record = {
        "invoice_id": invoice_id,
        "status": result["decision"],
        "reason": result["reason_code"],
        "other_reasons": result.get("other_reasons", []),
        "approval_required": result["approval_required"],
        "approval_status": result["approval_status"],
        "time": datetime.now(timezone.utc).isoformat(),
    }
    with (mock / "erp_payment_status.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if result["decision"] == "hold":
        outbox = mock / "outbox"
        outbox.mkdir(parents=True, exist_ok=True)
        line_text = "\n".join(
            f"- {line.get('line_id', '')}: invoiced {line.get('invoiced')}; expected {line.get('expected')}; action: {line.get('action')}"
            for line in result.get("lines", [])
        )
        if not line_text:
            line_text = "- Hold is pending a stores/finance review."
        email = (
            f"# Vendor hold notice: {invoice_id}\n\n"
            f"Reason: {result['reason_code']}\n\n"
            f"{line_text}\n\n"
            "Please send a credit note, corrected invoice, or proof of delivery as applicable.\n"
        )
        (outbox / f"{invoice_id}.md").write_text(email, encoding="utf-8")
