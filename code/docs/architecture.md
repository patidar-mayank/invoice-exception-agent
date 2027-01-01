# Invoice Exception Desk Architecture

```mermaid
flowchart TD
    Case[Case JSON] --> Orchestrator[LangGraph Orchestrator StateGraph]
    Orchestrator --> Preflight[Routing context ToolNode]
    Preflight --> Plan[Groq Pydantic plan + conditional dispatch]
    Plan --> PO[PO and 3-Way Match Specialist StateGraph]
    PO --> POTools[LangGraph ToolNode]
    POTools --> SQLite[(ap.sqlite)]
    POTools --> InvoiceLines[invoice_lines]
    POTools --> POData[purchase_orders / po_lines]
    POTools --> GRNData[goods_receipts / grn_lines]

    Plan --> Policy[Policy, Agreement and Tax Specialist StateGraph]
    Policy --> PolicyTools[LangGraph ToolNode]
    PolicyTools --> PolicyDoc[AP policy md]
    PolicyTools --> AgreementDocs[Vendor agreement md]
    PolicyTools --> ItemVendor[items / vendors]

    Plan --> Duplicate[Duplicate and Email Specialist StateGraph]
    Duplicate --> DuplicateTools[LangGraph ToolNode]
    DuplicateTools --> Prior[Prior invoices / payments]
    DuplicateTools --> EmailDocs[Vendor email md]

    Plan --> Agreement[Signed Price Agreement Specialist StateGraph - conditional]
    Agreement --> AgreementTools[LangGraph ToolNode]
    AgreementTools --> AgreementDocs
    Agreement --> Findings

    PO --> Findings[Groq findings + deterministic verification]
    Policy --> Findings
    Duplicate --> Findings
    Findings --> Engine[Deterministic Decision Engine]
    Engine --> Result[pay / hold / escalate]
    Result --> Schema[Pydantic and JSON Schema validation]
    Schema --> Storage[code/mock_system]
    Storage --> ERP[erp_payment_status.jsonl]
    Storage --> Outbox[Vendor hold email]
    Result --> Logs[code/logs/model_calls.jsonl]
```

The orchestrator uses a Groq planner to choose the route after retrieving routing facts through its `ToolNode`; the required invoice-control specialists always run, while the signed-agreement specialist is conditional. Each specialist follows Groq tool selection -> authorized `ToolNode` -> Groq structured finding -> deterministic verification/retry. All database and Markdown retrieval is executed by LangChain `@tool` functions through the orchestrator or specialist `ToolNode`. The deterministic decision engine is the sole authority for `decision`, `reason_code`, and approval requirements.
