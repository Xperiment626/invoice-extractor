import copy
import json
from decimal import Decimal
from pathlib import Path

import pytest

from invoice_extractor.batch import build_batch_requests, collect, submit
from invoice_extractor.checks import arithmetic_issues, grounding_issues, numbers_in
from invoice_extractor.cli import main as cli_main
from invoice_extractor.evals import field_match, line_item_scores, load_cases, run_eval
from invoice_extractor.extractor import Document, Extractor
from invoice_extractor.fake import FakeAnthropic, scripted
from invoice_extractor.schema import Invoice, tool_definition

DATA = Path(__file__).resolve().parents[1] / "data"


def gold(name: str) -> dict:
    return json.loads((DATA / "gold" / f"{name}.json").read_text(encoding="utf-8"))["invoice"]


def doc(name: str) -> Document:
    return Document.from_path(next((DATA / "invoices").glob(name + ".*")))


# ---------- schema ----------

def test_tool_schema_is_self_contained_and_strict():
    schema = tool_definition()["input_schema"]
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) >= {"vendor_name", "invoice_number", "issue_date", "currency", "line_items", "total"}
    assert schema["properties"]["line_items"]["items"]["additionalProperties"] is False


def test_every_gold_label_is_valid_against_the_schema():
    for path in (DATA / "gold").glob("*.json"):
        Invoice.model_validate(json.loads(path.read_text(encoding="utf-8"))["invoice"])


# ---------- checks ----------

def test_numbers_are_read_in_both_conventions():
    found = numbers_in("Total 1.512,25 and 2,442.48 and £135.40 and -52.80")
    assert {Decimal("1512.25"), Decimal("2442.48"), Decimal("135.40"), Decimal("-52.80")} <= found


def test_clean_invoices_pass_arithmetic_and_grounding():
    for path in (DATA / "gold").glob("*.json"):
        name = path.stem
        inv = Invoice.model_validate(gold(name))
        issues = arithmetic_issues(inv) + grounding_issues(inv, doc(name).text)
        if name == "inv09_quickprint_wrong_total":
            assert [i.code for i in issues] == ["total_math"]
        else:
            assert issues == [], (name, issues)


def test_hallucinated_invoice_number_is_caught():
    inv = Invoice.model_validate({**gold("inv10_northwind"), "invoice_number": "NW-99999"})
    assert any(i.code == "not_in_document" for i in grounding_issues(inv, doc("inv10_northwind").text))


def test_order_number_instead_of_invoice_number_is_not_flagged_by_grounding_but_fails_eval():
    # SO-88120 is in the document, so grounding can't catch it; the eval does.
    assert not field_match("invoice_number", "NW-30418", "SO-88120")


def test_wrong_line_math_is_caught():
    data = gold("inv01_acme_us")
    data["line_items"][1]["amount"] = 189.98
    codes = {i.code for i in arithmetic_issues(Invoice.model_validate(data))}
    assert {"line_math", "subtotal_math"} <= codes


# ---------- extractor ----------

def test_request_uses_forced_tool_and_prompt_caching():
    ex = Extractor(FakeAnthropic(scripted([])))
    req = ex.build_request(doc("inv01_acme_us"))
    assert req["tool_choice"] == {"type": "tool", "name": "record_invoice"}
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "A-10023" in req["messages"][0]["content"][0]["text"]


def test_self_correction_fixes_a_misread_number():
    wrong = copy.deepcopy(gold("inv07_tecnosur_ocr"))
    wrong["line_items"][0]["amount"] = 1.29
    client = FakeAnthropic(scripted([wrong, gold("inv07_tecnosur_ocr")]))

    result = Extractor(client).extract(doc("inv07_tecnosur_ocr"))

    assert result.attempts == 2 and not result.needs_review
    retry = client.messages.calls[1]["messages"]
    assert retry[1]["role"] == "assistant" and retry[2]["content"][0]["type"] == "tool_result"
    assert "line_math" in retry[2]["content"][0]["content"]
    assert result.usage.input_tokens == 2400  # usage summed across attempts


def test_inconsistent_document_is_flagged_not_fixed():
    g = gold("inv09_quickprint_wrong_total")
    result = Extractor(FakeAnthropic(scripted([g, g]))).extract(doc("inv09_quickprint_wrong_total"))
    assert result.needs_review and result.invoice.total == 150.0
    assert [i.code for i in result.issues] == ["total_math"]


def test_schema_errors_are_retried_then_reported():
    bad = {**gold("inv04_freelancer"), "issue_date": "20 Nov 2026", "currency": "usd"}
    result = Extractor(FakeAnthropic(scripted([bad, bad]))).extract(doc("inv04_freelancer"))
    assert result.invoice is None and result.needs_review
    assert {i.code for i in result.issues} == {"schema"}


def test_api_errors_do_not_crash():
    def boom(_):
        raise TimeoutError("upstream timeout")

    result = Extractor(FakeAnthropic(boom)).extract(doc("inv01_acme_us"))
    assert result.needs_review and result.error.startswith("TimeoutError")


def test_unsupported_files_are_rejected(tmp_path):
    p = tmp_path / "invoice.docx"
    p.write_bytes(b"x")
    with pytest.raises(ValueError):
        Document.from_path(p)


# ---------- batch ----------

def test_batch_round_trip(tmp_path):
    names = ["inv01_acme_us", "inv09_quickprint_wrong_total"]
    golds = {gold(n)["invoice_number"]: gold(n) for n in names}
    client = FakeAnthropic(lambda req: next(g for num, g in golds.items() if num in json.dumps(req["messages"])))
    ex = Extractor(client)
    docs = [doc(n) for n in names]

    assert [r["custom_id"] for r in build_batch_requests(ex, docs)] == names
    batch_id = submit(ex, docs)
    summary = collect(ex, batch_id, {d.doc_id: d for d in docs}, tmp_path)

    assert summary["ok"] == ["inv01_acme_us"] and summary["needs_review"] == ["inv09_quickprint_wrong_total"]
    saved = json.loads((tmp_path / "inv09_quickprint_wrong_total.json").read_text())
    assert saved["needs_review"] and saved["issues"]


def test_batch_rejects_duplicate_ids():
    ex = Extractor(FakeAnthropic(scripted([])))
    with pytest.raises(ValueError):
        build_batch_requests(ex, [doc("inv01_acme_us"), doc("inv01_acme_us")])


# ---------- evals ----------

@pytest.mark.parametrize("name,gold_v,pred_v,ok", [
    ("vendor_name", "Laura Gómez", "Laura Gomez – Brand & Logo Design", True),
    ("vendor_name", "Tecnosur Cia. Ltda.", "TECNOSUR CIA. LTDA.", True),
    ("vendor_name", "Northwind Traders", "SmartStrads", False),
    ("vendor_tax_id", "GB987654321", "GB 987 6543 21", True),
    ("total", 892.5, 892.50, True),
    ("total", 892.5, 89.25, False),
    ("due_date", None, None, True),
    ("due_date", None, "2026-12-01", False),
])
def test_field_matching(name, gold_v, pred_v, ok):
    assert field_match(name, gold_v, pred_v) is ok


def test_line_item_matching_needs_amount_and_description():
    g = [{"description": "Chai", "amount": 216.0}, {"description": "Chang", "amount": 114.0}]
    p = [{"description": "Chai tea", "amount": 216.0}, {"description": "Chang", "amount": 141.0}]
    assert line_item_scores(g, p) == (1, 2, 2)


def test_eval_report_scores_a_bad_model_honestly():
    def careless(req):
        text = json.dumps(req["messages"][0])
        g = copy.deepcopy(next(x for x in (gold(p.stem) for p in (DATA / "gold").glob("*.json")) if x["invoice_number"] in text))
        g["issue_date"] = "2026-01-01"  # always wrong
        return g

    report = run_eval(Extractor(FakeAnthropic(careless), max_retries=0), load_cases(DATA), mode="offline")
    s = report.summary()
    assert s["field_accuracy"]["issue_date"] == 0.0
    assert s["all_fields_correct"] == 0.0
    assert "Offline run" in report.markdown()


def test_cli_offline_eval_writes_reports(tmp_path, capsys):
    assert cli_main(["--offline", "eval", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "eval-offline.json").read_text())["summary"]
    assert summary["docs"] == 10 and summary["retried_docs"] == 2 and summary["review_flag_agreement"] == 1.0
