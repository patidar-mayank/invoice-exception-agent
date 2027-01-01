# How I used AI coding tools

I used GitHub Copilot / the Copilot coding environment as an implementation assistant.

- It inspected the starter repository, policy documents, JSON schema, sample cases, and SQLite tables.
- It implemented the LangGraph orchestrator/specialists, LangChain tools, Pydantic schemas, deterministic decision engine, CLI, mock storage, tests, and documentation.
- I reviewed the policy priority and ₹5,00,000 threshold directly from `docs/ap_policy.md`.
- I reviewed the generated baseline outputs and compared all supplied expected decisions, reasons, amounts, citations, and approval requirements.
- I reran the 10-case suite and reviewed the generated score report.

No API key or `.env` value was inserted into source files. Runtime provider settings are documented in `.env.example`.

Workflow tests use a local mock Groq provider; they exercise routing, tool calls, structured findings, and retries without making live Groq requests.
