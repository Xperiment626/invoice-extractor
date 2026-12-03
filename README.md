# invoice-extractor

[![ci](https://github.com/Xperiment626/invoice-extractor/actions/workflows/ci.yml/badge.svg)](https://github.com/Xperiment626/invoice-extractor/actions/workflows/ci.yml)

**Interactive demo (runs in the browser, no API calls):** https://xperiment626.github.io/ai-demos/invoice.html

**Turn invoices (text, PDF or images) into validated JSON with Claude, and measure how well it works before you trust it.**

Built for accounts-payable style workloads: invoices from many vendors, countries and formats (US, Ecuador, Germany, UK, Mexico; dates day-first or month-first; `1.290,00` vs `1,290.00`; noisy OCR). The goal is not just "call an LLM and get JSON". It's knowing which results you can post automatically and which need a person.

```
document ──▶ Claude (forced tool call, JSON Schema from Pydantic)
                │
                ▼
           schema validation ──▶ arithmetic checks ──▶ grounding checks
                │                                          │
                └──── fails? send the errors back, one retry ◀┘
                │
                ▼
        clean ─▶ auto-post            issues ─▶ needs_review queue (with reasons)
```

## Highlights

- **Structured output by construction.** The `Invoice` Pydantic model generates the tool's JSON Schema and validates the response, so prompt and parser can't drift. `tool_choice` forces exactly one `record_invoice` call.
- **Checks beyond the schema.**
  - *Arithmetic*: quantity × unit price = line amount, lines add up to the subtotal, subtotal + tax = total, due date after issue date.
  - *Grounding (anti-hallucination)*: the invoice number, tax id and total must actually appear in the document, reading numbers in both US and European formats and tolerating common OCR swaps (`0`/`O`, `1`/`l`).
- **Self-correction.** When a check fails, the failed checks go back to Claude as a `tool_result` with `is_error: true` and it re-reads the document once. A misread `1.290,00` gets fixed. A document that is itself wrong (printed total ≠ subtotal + tax) is reported as printed and **flagged**, not silently "corrected".
- **Prompt caching.** The system prompt and tool schema are the same for every document and are marked `cache_control: ephemeral`, so repeated calls read them from cache.
- **Batch mode.** `batch submit` / `batch collect` use the Message Batches API for backlogs (lower price, asynchronous). Results get the same checks; failures are listed for a synchronous re-run.
- **Evals that compare runs.** A labelled set of 10 invoices with edge cases (order number vs invoice number, two dates, discounts as negative lines, no tax, OCR noise, a vendor's wrong total). The harness scores each field, line items (precision/recall/F1), whether the review flag matches the label, retries, tokens, cost and latency, and writes Markdown + JSON reports so you can diff a prompt or model change before shipping it.
- **Offline mode.** `--offline` swaps in a fake client so tests, CI and demos run with no API key and no cost.

## Quick start

```bash
pip install -e ".[dev,pdf]"

# no API key needed
invoice-extractor --offline eval          # pipeline check on the labelled set
pytest -q                                 # 26 tests

# with a key
export ANTHROPIC_API_KEY=...
invoice-extractor extract data/invoices/inv07_tecnosur_ocr.txt
invoice-extractor eval                    # real model, writes reports/eval-<model>.md
invoice-extractor --model <other-model> eval   # compare models side by side

invoice-extractor batch submit data/invoices/*.txt          # prints a batch id
invoice-extractor batch collect <batch_id> data/invoices/*.txt --out out/
```

Example output (trimmed):

```json
{
  "doc_id": "inv09_quickprint_wrong_total",
  "invoice": { "vendor_name": "QuickPrint Co.", "invoice_number": "QP-7781", "subtotal": 140.0, "tax": 0.0, "total": 150.0, "...": "..." },
  "needs_review": true,
  "issues": ["[total_math] subtotal + tax = 140.00, total is 150.00"],
  "attempts": 2
}
```

## Eval set

| File | What it tests |
|---|---|
| inv01_acme_us | US format, MM/DD dates, sales tax |
| inv02_andina_ec | Ecuadorian *factura*, RUC, DD/MM dates, IVA 15% |
| inv03_mueller_de | German: `02.09.2026`, `120,00 €`, USt-IdNr |
| inv04_freelancer | No tax, no due date, vendor name with a tagline |
| inv05_cloudnest | Discount as a negative line item |
| inv06_brightline_uk | GBP, VAT number with spaces |
| inv07_tecnosur_ocr | OCR noise and `1.290,00` style numbers |
| inv08_papeleria_mx | MXN, RFC, IVA 16% |
| inv09_quickprint_wrong_total | Vendor's total is wrong: must be flagged, not fixed |
| inv10_northwind | Order vs invoice number and date: pick the right ones |

Live results depend on the model you run, so reports aren't committed; run `invoice-extractor eval` with your key to produce them. Cost estimates need `PRICE_INPUT_PER_MTOK` / `PRICE_OUTPUT_PER_MTOK` (prices change, so they aren't hard-coded).

## Layout

```
src/invoice_extractor/
  schema.py      Pydantic models → tool JSON Schema
  extractor.py   request building, forced tool use, retries, usage tracking
  checks.py      arithmetic and grounding checks
  batch.py       Message Batches submit/collect
  evals.py       scoring and reports
  fake.py        offline client
  cli.py         command line
data/invoices    sample documents      data/gold   expected JSON
tests/           pytest
```

## Notes

- Grounding checks need the document text. For `.txt` files and text PDFs (with `pypdf` installed) they always run; for images they're skipped and only arithmetic checks apply.
- The sample invoices are synthetic. Companies, tax ids and people in them are made up.

## License

MIT
