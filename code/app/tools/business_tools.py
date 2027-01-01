import re
import sqlite3

from langchain_core.tools import tool

from ..config import DATA_DIR


def _connect() -> sqlite3.Connection:
    db = (DATA_DIR / "data" / "ap.sqlite").resolve()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _rows(con: sqlite3.Connection, query: str, args: tuple = ()) -> list[dict]:
    return [dict(row) for row in con.execute(query, args)]


def _one(con: sqlite3.Connection, query: str, args: tuple) -> dict | None:
    row = con.execute(query, args).fetchone()
    return dict(row) if row else None


@tool
def get_invoice_routing_context(invoice_id: str) -> dict:
    """Orchestrator preflight: return only facts needed to select specialist agents."""
    con = _connect()
    try:
        invoice = _one(con, "SELECT * FROM invoices WHERE invoice_id=?", (invoice_id,))
        if not invoice:
            return {
                "invoice_found": False,
                "invoice_id": invoice_id,
                "po_found": False,
                "has_goods_receipt": False,
                "has_signed_agreement": False,
                "amount": None,
                "vendor_status": None,
                "bank_account_changed_on": None,
            }
        vendor = _one(con, "SELECT * FROM vendors WHERE vendor_id=?", (invoice["vendor_id"],))
        po = _one(con, "SELECT * FROM purchase_orders WHERE po_id=?", (invoice["po_id"],))
        grn = _one(con, "SELECT grn_id FROM goods_receipts WHERE po_id=? LIMIT 1", (invoice["po_id"],))
        agreements = _vendor_agreements(invoice["vendor_id"])
        return {
            "invoice_found": True,
            "invoice_id": invoice_id,
            "vendor_id": invoice["vendor_id"],
            "po_id": invoice["po_id"],
            "po_found": po is not None,
            "has_goods_receipt": grn is not None,
            "has_signed_agreement": bool(agreements),
            "agreement_ids": list(dict.fromkeys(item["agreement_id"] for item in agreements)),
            "amount": float(invoice["total"]),
            "vendor_status": vendor["status"] if vendor else None,
            "bank_account_changed_on": vendor.get("bank_account_changed_on") if vendor else None,
        }
    finally:
        con.close()


@tool
def get_invoice_bundle(invoice_id: str) -> dict:
    """Authorized PO-match tool: retrieve the invoice, PO, GRN, and all matching lines."""
    con = _connect()
    try:
        invoice = _one(con, "SELECT * FROM invoices WHERE invoice_id=?", (invoice_id,))
        if not invoice:
            return {"invoice": None, "invoice_lines": [], "po": None, "po_lines": [],
                    "grns": [], "grn_lines": [], "items": []}
        po_id = invoice["po_id"]
        invoice_lines = _rows(con, "SELECT * FROM invoice_lines WHERE invoice_id=? ORDER BY line_no", (invoice_id,))
        po = _one(con, "SELECT * FROM purchase_orders WHERE po_id=?", (po_id,))
        po_lines = _rows(con, "SELECT * FROM po_lines WHERE po_id=? ORDER BY line_no", (po_id,))
        grns = _rows(con, "SELECT * FROM goods_receipts WHERE po_id=? ORDER BY grn_id", (po_id,))
        grn_lines = []
        for grn in grns:
            grn_lines.extend(_rows(
                con, "SELECT * FROM grn_lines WHERE grn_id=? ORDER BY po_line_no",
                (grn["grn_id"],),
            ))
        item_codes = list(dict.fromkeys([line["item_code"] for line in invoice_lines]))
        items = []
        for item_code in item_codes:
            item = _one(con, "SELECT * FROM items WHERE item_code=?", (item_code,))
            if item:
                items.append(item)
        return {
            "invoice": invoice,
            "invoice_lines": invoice_lines,
            "po": po,
            "po_lines": po_lines,
            "grns": grns,
            "grn_lines": grn_lines,
            "items": items,
        }
    finally:
        con.close()


def _vendor_agreements(vendor_id: str) -> list[dict]:
    path = DATA_DIR / "docs" / "vendor_agreements" / f"{vendor_id}.md"
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    agreement_id_match = re.search(r"# Price revision agreement (AGR-\d+)", text)
    agreement_id = agreement_id_match.group(1) if agreement_id_match else path.stem
    months = {
        "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
        "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
    }
    rows = re.findall(
        r"\|\s*(IT-\d+)\s*\|[^|]*\|\s*₹([\d,]+(?:\.\d+)?)\s*\|\s*([\d]{1,2}\s+[A-Za-z]+\s+\d{4})\s*\|",
        text,
    )
    agreements = []
    for item_code, price, date_text in rows:
        day, month, year = date_text.split()
        effective = f"{int(year):04d}-{months[month]:02d}-{int(day):02d}"
        agreements.append({
            "agreement_id": agreement_id,
            "item_code": item_code,
            "revised_price": float(price.replace(",", "")),
            "effective_from": effective,
        })
    return agreements


@tool
def get_vendor_policy_context(invoice_id: str) -> dict:
    """Authorized policy tool: retrieve the policy, vendor, items, and signed agreement."""
    con = _connect()
    try:
        invoice = _one(con, "SELECT * FROM invoices WHERE invoice_id=?", (invoice_id,))
        if not invoice:
            policy = (DATA_DIR / "docs" / "ap_policy.md").read_text(encoding="utf-8")
            return {"invoice": None, "vendor": None, "items": [], "agreements": [], "policy": policy}
        vendor = _one(con, "SELECT * FROM vendors WHERE vendor_id=?", (invoice["vendor_id"],))
        invoice_lines = _rows(
            con, "SELECT * FROM invoice_lines WHERE invoice_id=? ORDER BY line_no", (invoice_id,)
        )
        po_lines = _rows(
            con, "SELECT * FROM po_lines WHERE po_id=? ORDER BY line_no", (invoice["po_id"],)
        )
        items = []
        for line in invoice_lines:
            item = _one(con, "SELECT * FROM items WHERE item_code=?", (line["item_code"],))
            if item:
                items.append(item)
        policy = (DATA_DIR / "docs" / "ap_policy.md").read_text(encoding="utf-8")
        return {
            "invoice": invoice,
            "invoice_lines": invoice_lines,
            "po_lines": po_lines,
            "vendor": vendor,
            "items": items,
            "agreements": _vendor_agreements(invoice["vendor_id"]),
            "policy": policy,
        }
    finally:
        con.close()


@tool
def get_duplicate_context(invoice_id: str) -> dict:
    """Authorized duplicate/fraud tool: retrieve prior invoices, payments, vendor, and vendor email."""
    con = _connect()
    try:
        invoice = _one(con, "SELECT * FROM invoices WHERE invoice_id=?", (invoice_id,))
        if not invoice:
            return {"invoice": None, "prior_invoices": [], "payments": [], "vendor": None, "email": None}
        prior = _rows(
            con,
            "SELECT * FROM invoices WHERE vendor_id=? AND invoice_id<>? ORDER BY invoice_date",
            (invoice["vendor_id"], invoice_id),
        )
        payments = _rows(
            con,
            "SELECT * FROM payments WHERE invoice_id=? OR vendor_id=?",
            (invoice_id, invoice["vendor_id"]),
        )
        vendor = _one(con, "SELECT * FROM vendors WHERE vendor_id=?", (invoice["vendor_id"],))
        email_path = DATA_DIR / "docs" / "vendor_emails" / f"{invoice_id}.md"
        email = email_path.read_text(encoding="utf-8") if email_path.is_file() else None
        return {
            "invoice": invoice,
            "prior_invoices": prior,
            "payments": payments,
            "vendor": vendor,
            "email": email,
        }
    finally:
        con.close()
