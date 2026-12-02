"""The structured output we want from every invoice, as Pydantic models.

The same models produce the JSON Schema sent to Claude as a tool definition and
validate whatever comes back, so the prompt and the parser can't drift apart.
"""
from __future__ import annotations

import copy
from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(description="Item text as printed, without quantity or prices.")
    quantity: float = Field(description="Quantity. Use 1 when the invoice shows no quantity.")
    unit_price: float = Field(description="Price per unit as printed. Negative for discounts.")
    amount: float = Field(description="Line total as printed. Negative for discounts or credits.")


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vendor_name: str = Field(description="Legal or trading name of the seller (who issued the invoice).")
    vendor_tax_id: Optional[str] = Field(
        default=None,
        description="Seller tax id exactly as printed (RUC, RFC, VAT, USt-IdNr, EIN...). null if not shown.",
    )
    invoice_number: str = Field(description="The invoice number (not an order, folio of another document, or customer id).")
    issue_date: date = Field(description="Invoice issue date as YYYY-MM-DD. Not the order or delivery date.")
    due_date: Optional[date] = Field(default=None, description="Payment due date as YYYY-MM-DD, null if not printed.")
    currency: str = Field(pattern=r"^[A-Z]{3}$", description="ISO 4217 code, e.g. USD, EUR, GBP, MXN.")
    line_items: list[LineItem] = Field(description="Every billable line, in order, including discounts and shipping.")
    subtotal: float = Field(description="Amount before tax as printed.")
    tax: float = Field(description="Total tax as printed. 0 when the invoice shows no tax.")
    total: float = Field(description="Grand total as printed, even if it looks wrong.")

    @field_validator("vendor_name", "invoice_number")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v.strip()


TOOL_NAME = "record_invoice"


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic emits $defs/$ref. Inline them so the tool schema is self-contained."""
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def tool_definition() -> dict[str, Any]:
    return {
        "name": TOOL_NAME,
        "description": "Record the fields extracted from one invoice. Copy values as printed; never invent missing data.",
        "input_schema": _inline_refs(Invoice.model_json_schema()),
    }
