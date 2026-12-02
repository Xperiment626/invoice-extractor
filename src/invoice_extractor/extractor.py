"""Invoice extraction with Claude: forced tool use for structured output, validation,
and one self-correction round when the result doesn't check out."""
from __future__ import annotations

import base64
import json
import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from .checks import Issue, arithmetic_issues, grounding_issues
from .schema import TOOL_NAME, Invoice, tool_definition

DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT = """You extract data from invoices for an accounts-payable system.

Rules:
- Call the record_invoice tool exactly once with the fields of the invoice in the document.
- Copy values as printed. Never guess or fill in data that is not in the document; use null for optional fields that are missing.
- Dates: output YYYY-MM-DD. Read the document's convention: 11/03/2026 on a US invoice is November 3; 15/10/2026 or 02.09.2026 on a Latin American or European invoice is day first.
- Numbers: output plain numbers with a dot as decimal separator. "1.290,00" means 1290.00; "1,290.00" also means 1290.00.
- The seller is the company that issued the invoice, not the customer.
- If there is an order number and an invoice number, use the invoice number. Same for order date vs invoice date.
- Discounts and credits are line items with negative amounts.
- Report totals exactly as printed even if they look wrong. Do not "fix" the document."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def add(self, u: Any) -> None:
        for name in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            setattr(self, name, getattr(self, name) + (getattr(u, name, 0) or 0))


@dataclass
class ExtractionResult:
    doc_id: str
    invoice: Optional[Invoice]
    issues: list[Issue] = field(default_factory=list)
    attempts: int = 0
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0
    error: Optional[str] = None

    @property
    def needs_review(self) -> bool:
        return self.invoice is None or bool(self.issues)

    def to_json(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "invoice": self.invoice.model_dump(mode="json") if self.invoice else None,
            "needs_review": self.needs_review,
            "issues": [str(i) for i in self.issues],
            "attempts": self.attempts,
            "usage": vars(self.usage),
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


@dataclass(frozen=True)
class Document:
    doc_id: str
    content: list[dict[str, Any]]  # Claude content blocks
    text: Optional[str]  # plain text for grounding checks, when we have it

    @classmethod
    def from_path(cls, path: str | Path) -> "Document":
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix in {".txt", ".md", ".csv"}:
            text = p.read_text(encoding="utf-8")
            return cls(p.stem, [{"type": "text", "text": f"<document>\n{text}\n</document>"}], text)
        data = base64.standard_b64encode(p.read_bytes()).decode()
        if suffix == ".pdf":
            block = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}}
            return cls(p.stem, [block], _pdf_text(p))
        media = mimetypes.guess_type(p.name)[0]
        if media in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            return cls(p.stem, [{"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}], None)
        raise ValueError(f"Unsupported file type: {p.name}")


def _pdf_text(p: Path) -> Optional[str]:
    try:
        from pypdf import PdfReader  # optional dependency
    except ImportError:
        return None
    text = "\n".join((page.extract_text() or "") for page in PdfReader(p).pages).strip()
    return text or None


class Extractor:
    def __init__(self, client: Any, model: str = DEFAULT_MODEL, max_retries: int = 1, max_tokens: int = 2000):
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self.max_tokens = max_tokens

    def build_request(self, doc: Document) -> dict[str, Any]:
        """One Messages API request. The system prompt and tool schema are identical for every
        document, so they're marked for prompt caching: after the first call they're read
        from cache at a fraction of the input price."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "tools": [tool_definition()],
            "tool_choice": {"type": "tool", "name": TOOL_NAME},
            "messages": [{"role": "user", "content": [*doc.content, {"type": "text", "text": "Extract this invoice."}]}],
        }

    def extract(self, doc: Document) -> ExtractionResult:
        result = ExtractionResult(doc.doc_id, None)
        request = self.build_request(doc)
        started = time.perf_counter()
        try:
            for attempt in range(1, self.max_retries + 2):
                result.attempts = attempt
                response = self.client.messages.create(**request)
                result.usage.add(response.usage)
                tool_use = next((b for b in response.content if getattr(b, "type", None) == "tool_use"), None)
                if tool_use is None:
                    result.invoice, result.issues = None, [Issue("no_tool_call", "model did not call record_invoice")]
                    break

                invoice, issues = self.parse_and_check(tool_use.input, doc)
                result.invoice, result.issues = invoice, issues
                if not issues or attempt > self.max_retries:
                    break

                # Self-correction: show the model exactly what failed and let it re-read the document.
                request = {
                    **request,
                    "messages": [
                        *request["messages"],
                        {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use.id, "name": TOOL_NAME, "input": tool_use.input}]},
                        {"role": "user", "content": [{
                            "type": "tool_result",
                            "tool_use_id": tool_use.id,
                            "is_error": True,
                            "content": "These checks failed:\n" + "\n".join(f"- {i}" for i in issues)
                                       + "\nRe-read the document and call record_invoice again. If the document itself is "
                                         "inconsistent (for example a printed total that doesn't add up), keep the printed values.",
                        }]},
                    ],
                }
        except Exception as exc:  # API/network errors: report, don't crash a whole batch
            result.error = f"{type(exc).__name__}: {exc}"
            result.issues.append(Issue("api_error", result.error))
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    @staticmethod
    def parse_and_check(raw: Any, doc: Document) -> tuple[Optional[Invoice], list[Issue]]:
        try:
            invoice = Invoice.model_validate(raw)
        except ValidationError as exc:
            return None, [Issue("schema", f"{'.'.join(map(str, e['loc']))}: {e['msg']}") for e in exc.errors()]
        issues = arithmetic_issues(invoice)
        if doc.text:
            issues += grounding_issues(invoice, doc.text)
        return invoice, issues


def dumps(result: ExtractionResult) -> str:
    return json.dumps(result.to_json(), ensure_ascii=False, indent=2)
