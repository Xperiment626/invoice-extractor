"""Evaluation harness: run the extractor over a labelled set and score it field by field.

Run it before every prompt or model change and compare reports. Scores are
deterministic (no LLM judge): extraction has right answers.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .checks import money
from .extractor import Document, ExtractionResult, Extractor

SCALAR_FIELDS = ["vendor_name", "vendor_tax_id", "invoice_number", "issue_date", "due_date", "currency", "subtotal", "tax", "total"]
MONEY_FIELDS = {"subtotal", "tax", "total"}
_LEGAL_SUFFIXES = {"sa", "inc", "ltd", "ltda", "gmbh", "cia", "co", "de", "cv", "llc", "the"}


@dataclass
class Case:
    doc: Document
    gold: dict[str, Any]
    expect_needs_review: bool


def load_cases(data_dir: Path) -> list[Case]:
    cases = []
    for gold_path in sorted((data_dir / "gold").glob("*.json")):
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        doc_path = next((data_dir / "invoices").glob(gold_path.stem + ".*"))
        cases.append(Case(Document.from_path(doc_path), gold["invoice"], gold.get("expect_needs_review", False)))
    return cases


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _name_tokens(s: str) -> set[str]:
    return {t for t in _norm_text(s).split() if t not in _LEGAL_SUFFIXES}


def field_match(name: str, gold: Any, pred: Any) -> bool:
    if gold is None or pred is None:
        return gold is None and pred is None
    if name in MONEY_FIELDS:
        return money(float(gold)) == money(float(pred))
    if name == "vendor_name":
        g, p = _name_tokens(gold), _name_tokens(pred)
        return bool(g) and g <= p  # every token of the gold name is present
    if name in {"vendor_tax_id", "invoice_number"}:
        return re.sub(r"[^0-9a-z]", "", str(gold).lower()) == re.sub(r"[^0-9a-z]", "", str(pred).lower())
    return str(gold) == str(pred)


def line_item_scores(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> tuple[int, int, int]:
    """(matched, gold_count, pred_count). A line matches if amount is equal and the
    description shares at least half of its words with the gold one."""
    unused = list(pred)
    matched = 0
    for g in gold:
        g_words = set(_norm_text(g["description"]).split())
        for p in unused:
            p_words = set(_norm_text(p.get("description", "")).split())
            overlap = len(g_words & p_words) / max(len(g_words), 1)
            if money(float(g["amount"])) == money(float(p.get("amount", 0))) and overlap >= 0.5:
                matched += 1
                unused.remove(p)
                break
    return matched, len(gold), len(pred)


@dataclass
class Report:
    model: str
    mode: str
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, case: Case, result: ExtractionResult) -> None:
        pred = result.invoice.model_dump(mode="json") if result.invoice else {}
        fields = {f: field_match(f, case.gold.get(f), pred.get(f)) if result.invoice else False for f in SCALAR_FIELDS}
        li = line_item_scores(case.gold["line_items"], pred.get("line_items", [])) if result.invoice else (0, len(case.gold["line_items"]), 0)
        self.rows.append({
            "doc_id": case.doc.doc_id,
            "fields": fields,
            "line_items": li,
            "needs_review": result.needs_review,
            "expect_needs_review": case.expect_needs_review,
            "attempts": result.attempts,
            "issues": [str(i) for i in result.issues],
            "usage": vars(result.usage),
            "latency_ms": result.latency_ms,
        })

    def summary(self) -> dict[str, Any]:
        n = len(self.rows) or 1
        per_field = {f: sum(r["fields"][f] for r in self.rows) / n for f in SCALAR_FIELDS}
        m = sum(r["line_items"][0] for r in self.rows)
        g = sum(r["line_items"][1] for r in self.rows)
        p = sum(r["line_items"][2] for r in self.rows)
        precision, recall = (m / p if p else 0.0), (m / g if g else 0.0)
        tokens = {k: sum(r["usage"][k] for r in self.rows) for k in self.rows[0]["usage"]} if self.rows else {}
        return {
            "docs": len(self.rows),
            "all_fields_correct": sum(all(r["fields"].values()) for r in self.rows) / n,
            "field_accuracy": per_field,
            "line_items": {"precision": precision, "recall": recall,
                           "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0},
            "review_flag_agreement": sum(r["needs_review"] == r["expect_needs_review"] for r in self.rows) / n,
            "retried_docs": sum(r["attempts"] > 1 for r in self.rows),
            "tokens": tokens,
            "cost_usd": estimate_cost(tokens),
            "avg_latency_ms": sum(r["latency_ms"] for r in self.rows) / n,
        }

    def markdown(self) -> str:
        s = self.summary()
        lines = [
            f"# Eval report: {self.model} ({self.mode})",
            "",
            f"_{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}, {s['docs']} documents_",
        ]
        if self.mode == "offline":
            lines += ["", "> Offline run with a fake client. It checks the pipeline, not model quality."]
        lines += [
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Documents with every field correct | {s['all_fields_correct']:.0%} |",
            f"| Line items F1 | {s['line_items']['f1']:.2f} (P {s['line_items']['precision']:.2f} / R {s['line_items']['recall']:.2f}) |",
            f"| Review flag agrees with label | {s['review_flag_agreement']:.0%} |",
            f"| Docs that needed a retry | {s['retried_docs']} |",
            f"| Tokens in / out / cache read | {s['tokens'].get('input_tokens', 0)} / {s['tokens'].get('output_tokens', 0)} / {s['tokens'].get('cache_read_input_tokens', 0)} |",
            f"| Estimated cost | {'$%.4f' % s['cost_usd'] if s['cost_usd'] is not None else 'set PRICE_* env vars'} |",
            f"| Avg latency | {s['avg_latency_ms']:.0f} ms |",
            "",
            "| Field | Accuracy |",
            "|---|---|",
            *[f"| {k} | {v:.0%} |" for k, v in s["field_accuracy"].items()],
            "",
            "## Per document",
            "",
            "| Document | Wrong fields | Lines matched | Review | Attempts |",
            "|---|---|---|---|---|",
        ]
        for r in self.rows:
            wrong = ", ".join(k for k, ok in r["fields"].items() if not ok) or "none"
            review = ("flagged" if r["needs_review"] else "clean") + (" ✓" if r["needs_review"] == r["expect_needs_review"] else " ✗")
            lines.append(f"| {r['doc_id']} | {wrong} | {r['line_items'][0]}/{r['line_items'][1]} | {review} | {r['attempts']} |")
        return "\n".join(lines) + "\n"


def estimate_cost(tokens: dict[str, int]) -> Optional[float]:
    """Prices change, so they come from env vars (USD per million tokens) instead of being hard-coded."""
    try:
        p_in = float(os.environ["PRICE_INPUT_PER_MTOK"])
        p_out = float(os.environ["PRICE_OUTPUT_PER_MTOK"])
    except (KeyError, ValueError):
        return None
    p_cache_write = float(os.environ.get("PRICE_CACHE_WRITE_PER_MTOK", p_in * 1.25))
    p_cache_read = float(os.environ.get("PRICE_CACHE_READ_PER_MTOK", p_in * 0.1))
    return (tokens.get("input_tokens", 0) * p_in + tokens.get("output_tokens", 0) * p_out
            + tokens.get("cache_creation_input_tokens", 0) * p_cache_write
            + tokens.get("cache_read_input_tokens", 0) * p_cache_read) / 1_000_000


def run_eval(extractor: Extractor, cases: list[Case], mode: str) -> Report:
    report = Report(extractor.model, mode)
    for case in cases:
        report.add(case, extractor.extract(case.doc))
    return report
