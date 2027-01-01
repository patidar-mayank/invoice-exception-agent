import json
from datetime import datetime, timezone
from typing import Iterable

from .config import CODE_DIR


LOG_DIR = CODE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def log_jsonl(event: dict) -> None:
    safe = dict(event)
    for key in ("api_key", "authorization", "password", "token"):
        safe.pop(key, None)
    path = LOG_DIR / "model_calls.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(safe, ensure_ascii=False) + "\n")


def log_model_call(
    case_id: str,
    agent_name: str,
    model_name: str,
    messages: Iterable,
    retry_attempt: int,
    validation_status: str,
    output_summary: str,
    latency_ms: int,
    error: str | None = None,
    tool_calls: list[str] | None = None,
) -> None:
    message_text = [str(getattr(message, "content", message)) for message in messages]
    log_jsonl({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "case_id": case_id,
        "agent_name": agent_name,
        "model_name": model_name,
        "input_token_message_metadata": {
            "message_count": len(message_text),
            "characters": sum(len(text) for text in message_text),
        },
        "tool_calls": tool_calls or [],
        "latency_ms": latency_ms,
        "retry_attempt": retry_attempt,
        "validation_status": validation_status,
        "output_summary": output_summary,
        "error": error,
    })
