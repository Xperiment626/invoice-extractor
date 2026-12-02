"""Checks that run after schema validation.

A response can be valid JSON and still be wrong. These checks catch the two failure
modes that matter in finance work: numbers that don't add up, and values that
aren't actually in the document (hallucinations).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .schema import Invoice

CENT = Decimal("0.01")
_NUMBER = re.compile(r"-?\d[\d.,\s]*\d|-?\d")


@dataclass(frozen=True)
class Issue:
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


def money(x: float) -> Decimal:
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


def arithmetic_issues(inv: Invoice, tolerance: Decimal = CENT) -> list[Issue]:
    issues: list[Issue] = []
    for i, li in enumerate(inv.line_items, 1):
        expected = money(li.quantity * li.unit_price)
        if abs(expected - money(li.amount)) > tolerance:
            issues.append(Issue("line_math", f"line {i}: {li.quantity} x {li.unit_price} = {expected}, but amount is {money(li.amount)}"))

    if inv.line_items:
        lines_sum = sum((money(li.amount) for li in inv.line_items), Decimal(0))
        if abs(lines_sum - money(inv.subtotal)) > tolerance:
            issues.append(Issue("subtotal_math", f"line amounts add up to {lines_sum}, subtotal is {money(inv.subtotal)}"))

    expected_total = money(inv.subtotal) + money(inv.tax)
    if abs(expected_total - money(inv.total)) > tolerance:
        issues.append(Issue("total_math", f"subtotal + tax = {expected_total}, total is {money(inv.total)}"))

    if inv.due_date and inv.due_date < inv.issue_date:
        issues.append(Issue("dates", f"due date {inv.due_date} is before issue date {inv.issue_date}"))
    return issues


def _alnum(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def numbers_in(text: str) -> set[Decimal]:
    """Every amount in the text, read both as 1,234.56 and as 1.234,56."""
    found: set[Decimal] = set()
    for raw in _NUMBER.findall(text):
        token = re.sub(r"\s", "", raw)
        for dec, thou in ((".", ","), (",", ".")):
            candidate = token.replace(thou, "")
            candidate = candidate.replace(dec, ".")
            if candidate.count(".") > 1:
                continue
            try:
                found.add(Decimal(candidate).quantize(CENT))
            except ArithmeticError:
                pass
    return found


def _ocr_normalize(s: str) -> str:
    # Common OCR swaps in scanned invoices: letter O for zero, l/I for one.
    return s.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"}))


def grounding_issues(inv: Invoice, source_text: str) -> list[Issue]:
    """Values that identify the document must appear in it."""
    issues: list[Issue] = []
    text_alnum = _alnum(source_text)
    text_alnum_ocr = _alnum(_ocr_normalize(source_text))

    if _alnum(inv.invoice_number) not in text_alnum and _alnum(_ocr_normalize(inv.invoice_number)) not in text_alnum_ocr:
        issues.append(Issue("not_in_document", f"invoice number '{inv.invoice_number}' does not appear in the document"))

    if inv.vendor_tax_id and _alnum(inv.vendor_tax_id) not in text_alnum and _alnum(_ocr_normalize(inv.vendor_tax_id)) not in text_alnum_ocr:
        issues.append(Issue("not_in_document", f"tax id '{inv.vendor_tax_id}' does not appear in the document"))

    amounts = numbers_in(source_text) | numbers_in(_ocr_normalize(source_text))
    if money(inv.total) not in amounts:
        issues.append(Issue("not_in_document", f"total {money(inv.total)} does not appear in the document"))
    return issues
