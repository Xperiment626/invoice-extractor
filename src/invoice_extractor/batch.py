"""Bulk extraction with the Message Batches API: about half the price of synchronous
calls, results within 24 hours (usually much sooner). Good for month-end backlogs.

Batch results get the same validation as synchronous ones. Documents that fail
checks are listed so they can be re-run synchronously, where self-correction applies.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .checks import Issue
from .extractor import Document, ExtractionResult, Extractor, Usage


def build_batch_requests(extractor: Extractor, docs: Iterable[Document]) -> list[dict[str, Any]]:
    requests = []
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate document id {doc.doc_id}")
        seen.add(doc.doc_id)
        requests.append({"custom_id": doc.doc_id[:64], "params": extractor.build_request(doc)})
    return requests


def submit(extractor: Extractor, docs: list[Document]) -> str:
    batch = extractor.client.messages.batches.create(requests=build_batch_requests(extractor, docs))
    return batch.id


def collect(extractor: Extractor, batch_id: str, docs_by_id: dict[str, Document], out_dir: Path) -> dict[str, Any]:
    """Write one JSON per document. Returns a summary, or the status if the batch isn't done."""
    batch = extractor.client.messages.batches.retrieve(batch_id)
    if batch.processing_status != "ended":
        return {"batch_id": batch_id, "status": batch.processing_status}

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"batch_id": batch_id, "status": "ended", "ok": [], "needs_review": [], "failed": []}
    for item in extractor.client.messages.batches.results(batch_id):
        doc = docs_by_id.get(item.custom_id) or Document(item.custom_id, [], None)
        result = ExtractionResult(item.custom_id, None, attempts=1)
        if item.result.type != "succeeded":
            result.error = item.result.type
            result.issues = [Issue("batch_" + item.result.type, "request did not succeed in the batch")]
            summary["failed"].append(item.custom_id)
        else:
            message = item.result.message
            result.usage = Usage()
            result.usage.add(message.usage)
            tool_use = next((b for b in message.content if b.type == "tool_use"), None)
            if tool_use is None:
                result.issues = [Issue("no_tool_call", "model did not call record_invoice")]
            else:
                result.invoice, result.issues = Extractor.parse_and_check(tool_use.input, doc)
            summary["needs_review" if result.needs_review else "ok"].append(item.custom_id)
        (out_dir / f"{item.custom_id}.json").write_text(json.dumps(result.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
