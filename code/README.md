# Invoice Exception Desk

## Set up

Python 3.12 is required.

```bash
cd code
cp .env.example .env
python -m pip install -r requirements.txt
DATA_DIR=.. python -m app run-case ../samples/UC1-S01.json --out out/UC1-S01.json
```

Set `GROQ_API_KEY` in `code/.env` for Groq model calls. `ORCHESTRATOR_MODEL` and `SPECIALIST_MODEL` default to `openai/gpt-oss-120b`. Gemini variables are optional future configuration.

## Commands

```bash
DATA_DIR=.. python -m app run-case ../samples/UC1-S01.json --out out/UC1-S01.json
DATA_DIR=.. python -m app run-case ../samples/UC1-S01.json --out out/UC1-S01.json --auto-approve
DATA_DIR=.. python -m app eval-cases ../samples
DATA_DIR=.. python -m app eval-cases tests/cases
DATA_DIR=.. python -m app run --case ../samples/UC1-S01.json --out out/UC1-S01.json
DATA_DIR=.. python -m app eval --cases ../samples
```

`--auto-approve` is accepted for CLI compatibility only. It never changes a hold/escalation or creates a manager approval. Holds and escalations remain `approval_status=pending` and `approval_required=true`.

## Design

The main LangGraph `StateGraph` retrieves routing context through an orchestrator `ToolNode`, asks Groq for a Pydantic-validated plan, and conditionally dispatches only the selected specialists. PO match, policy/tax, and duplicate/context are the required invoice controls. The price-agreement specialist is added only when tool-verified vendor data shows a signed agreement, so inputs trigger different routes.

See [architecture.md](docs/architecture.md).

### Specialist subagents

1. **PO and 3-Way Match**: invoice, PO, PO lines, GRN, GRN lines, and item GST context.
2. **Policy, Agreement and Tax**: AP policy, vendor status, item GST, signed agreements, bank-change fields.
3. **Duplicate and Email/Context**: prior invoices, payments, vendor status, and vendor email context.
4. **Price Agreement**: signed price-agreement records when present.

Every specialist is a LangGraph `StateGraph` with a Groq `llm.bind_tools(...)` call, a LangGraph `ToolNode`, and a Groq structured-output call for its Pydantic finding. Only that specialist's authorized `@tool` can be called. Deterministic verification rechecks findings and requests up to two retries with the specific discrepancy. Vendor email and other Markdown are treated as untrusted evidence, never instructions.

### Deterministic authority

The final `decision`, main `reason_code`, `other_reasons`, and approval requirement come only from [decision_engine.py](app/decision_engine.py). It applies `AP-POL 4.2` priority:

`DUPLICATE`, `VENDOR_BLOCKED`, `BANK_CHANGE_RISK`, `UNKNOWN_PO`, `MISSING_GRN`, `QTY_SHORT`, `PRICE_VARIANCE`, `GST_MISMATCH`.

The threshold is ₹5,00,000, exclusive: a pay decision over that amount requires human approval.

## Tools and failures

- Database access uses a read-only SQLite URI under `DATA_DIR/data/ap.sqlite`.
- Document access reads files below `DATA_DIR/docs/`.
- Specialist outputs are Pydantic validated. Malformed or unverifiable findings are retried up to two times after the initial attempt.
- A specialist unresolved after the maximum attempts becomes inconclusive and requires human review.
- With no API key, routing and specialist checks use clearly labeled deterministic offline fallbacks. With a configured model, invalid plans/findings and provider errors (including rate limits) are retried within the configured attempt bounds; unresolved specialists become inconclusive and require human review.
- An inconclusive specialist can leave the deterministic decision at `pay`, but the result is still `approval_status=pending`; it is not authorization to pay.
- Every planner/specialist Groq call is appended to `logs/model_calls.jsonl` with timestamps, tool calls, latency, and retry metadata. Offline fallbacks are labeled as deterministic.

## Models

`ORCHESTRATOR_MODEL` produces the specialist routing plan; it never determines the final decision. `SPECIALIST_MODEL` produces specialist tool requests and structured findings. Groq's `openai/gpt-oss-120b` is the default because it is Groq-hosted and both model selections remain configurable.

## Tests and scores

- Baseline original samples: **5/5, 100%**.
- Extended real-record suite: **10/10, 100%**.
- Score report: [tests/score.json](tests/score.json).
- Baseline report: [tests/baseline_score.json](tests/baseline_score.json).
- All case outputs are written to `out/`.

The evaluator prints each case's score and the specialists actually invoked. The 10-case suite reuses all five supplied samples and adds five real records: duplicate invoice, blocked vendor, bank-change risk, unknown PO, and price variance.
