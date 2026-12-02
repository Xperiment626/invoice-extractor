"""Command line entry point.

  invoice-extractor extract data/invoices/inv01_acme_us.txt
  invoice-extractor eval [--offline] [--model claude-haiku-5-5]
  invoice-extractor batch submit data/invoices/*.txt
  invoice-extractor batch collect <batch_id> data/invoices/*.txt --out out/
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

from .batch import collect, submit
from .evals import load_cases, run_eval
from .extractor import DEFAULT_MODEL, Document, Extractor, dumps
from .fake import FakeAnthropic

ROOT = Path(__file__).resolve().parents[2]


def real_client() -> Any:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Use --offline to try the pipeline without it.")
    import anthropic

    return anthropic.Anthropic(max_retries=3)


def offline_client(data_dir: Path) -> FakeAnthropic:
    """Answers from the gold labels. To exercise the self-correction path, the first answer
    for the OCR invoice misreads '1.290,00' as 1.29, the way a careless parser would."""
    golds = [json.loads(p.read_text(encoding="utf-8"))["invoice"] for p in sorted((data_dir / "gold").glob("*.json"))]

    def respond(request: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(request["messages"][0], ensure_ascii=False)
        gold = next(g for g in golds if g["invoice_number"] in text)
        answer = copy.deepcopy(gold)
        is_first_attempt = len(request["messages"]) == 1
        if is_first_attempt and gold["invoice_number"] == "001-001-000128833":
            answer["line_items"][0]["amount"] = 1.29
        return answer

    return FakeAnthropic(respond)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="invoice-extractor")
    ap.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL))
    ap.add_argument("--offline", action="store_true", help="use a fake client (no API calls, no cost)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="extract one or more files and print JSON")
    ex.add_argument("files", nargs="+")

    ev = sub.add_parser("eval", help="run the labelled eval set and write a report")
    ev.add_argument("--data", default=str(ROOT / "data"))
    ev.add_argument("--out", default=str(ROOT / "reports"))

    bt = sub.add_parser("batch", help="Message Batches API")
    bsub = bt.add_subparsers(dest="batch_cmd", required=True)
    bs = bsub.add_parser("submit")
    bs.add_argument("files", nargs="+")
    bc = bsub.add_parser("collect")
    bc.add_argument("batch_id")
    bc.add_argument("files", nargs="+", help="the same files you submitted (for grounding checks)")
    bc.add_argument("--out", default="out")

    args = ap.parse_args(argv)
    data_dir = Path(getattr(args, "data", ROOT / "data"))
    client = offline_client(data_dir) if args.offline else real_client()
    extractor = Extractor(client, model=args.model)

    if args.cmd == "extract":
        for f in args.files:
            print(dumps(extractor.extract(Document.from_path(f))))
        return 0

    if args.cmd == "eval":
        report = run_eval(extractor, load_cases(data_dir), mode="offline" if args.offline else "live")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        name = f"eval-{'offline' if args.offline else args.model}"
        (out / f"{name}.md").write_text(report.markdown(), encoding="utf-8")
        (out / f"{name}.json").write_text(json.dumps({"summary": report.summary(), "rows": report.rows}, indent=2), encoding="utf-8")
        print(report.markdown())
        return 0

    docs = [Document.from_path(f) for f in args.files]
    if args.batch_cmd == "submit":
        print(submit(extractor, docs))
        return 0
    summary = collect(extractor, args.batch_id, {d.doc_id: d for d in docs}, Path(args.out))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
