"""Command line: index | predict | evaluate | view  (see docs/BUILD.md)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config


def cmd_index(a) -> int:
    from .index import build

    manifest = build(Path(a.tickets), config.INDEX_DIR)
    print(json.dumps({"index_dir": str(config.INDEX_DIR), **manifest}, indent=1))
    return 0


def cmd_predict(a) -> int:
    from .guardrails import manual_fallback
    from .pipeline import Assistant

    assistant = Assistant()
    n = 0
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.input, encoding="utf-8-sig") as fin, open(out, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            if not line.strip():
                continue
            try:
                ticket = json.loads(line)
                pred = assistant.predict(ticket)
            except json.JSONDecodeError as e:   # unreadable line: still write one output line
                tid = _guess_id(line) or f"UNPARSED-LINE-{line_no}"
                pred = manual_fallback(tid, f"Ticket line {line_no} is not valid JSON; routed to a person.")
                pred["telemetry"] = {"latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0,
                                     "cost_usd": 0.0, "model": "none"}
                pred["debug"] = {"error": str(e)}
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            print(f"[predict] {n} {pred['ticket_id']} {pred['telemetry']['latency_ms']:.0f} ms "
                  f"({pred['telemetry']['model']})", file=sys.stderr, flush=True)
    print(f"[predict] wrote {n} predictions to {out}", file=sys.stderr)
    return 0


def _guess_id(line: str) -> str | None:
    import re

    m = re.search(r'"ticket_id"\s*:\s*"([^"]+)"', line)
    return m.group(1) if m else None


def cmd_evaluate(a) -> int:
    from .evaluate import run
    from .pipeline import Assistant

    pred_out = Path(a.predictions_out) if a.predictions_out else config.ROOT / "runs" / "eval_predictions.jsonl"
    out, diag = run(Path(a.gold), Path(a.out), pred_out, Assistant())
    print(json.dumps(out, indent=2))
    if a.verbose:
        print(json.dumps(diag, indent=1))
    else:
        print(json.dumps({k: v for k, v in diag.items() if k != "per_ticket"}, indent=1))
        for r in diag["per_ticket"]:
            if r["errors"]:
                print(f"  {r['ticket_id']}: wrong {', '.join(r['errors'])} | cited {r['cited']} "
                      f"gold {r['gold_sources']} | conf {r['confidence']}")
    print(f"predictions written to {pred_out}", file=sys.stderr)
    return 0


def cmd_view(a) -> int:
    from .view import find, render

    pred = find(Path(a.predictions), a.ticket_id)
    if pred is None:
        print(json.dumps({"error": f"ticket {a.ticket_id} not found in {a.predictions}"}))
        return 1
    print(json.dumps(render(pred, a.role, a.user, a.assigned_to), indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m solution", description="AI support ticket assistant")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("index", help="build the search index from past tickets + module notes")
    s.add_argument("--tickets", default=str(config.DEFAULT_TICKETS))
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("predict", help="analyse a JSONL file of tickets")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.set_defaults(fn=cmd_predict)

    s = sub.add_parser("evaluate", help="run on a gold file and write metrics.json")
    s.add_argument("--gold", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--predictions-out", help="where to save the predictions (default runs/eval_predictions.jsonl)")
    s.add_argument("--verbose", action="store_true", help="print per-ticket diagnostics")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("view", help="show one ticket as a given viewer would see it")
    s.add_argument("--predictions", required=True)
    s.add_argument("--ticket-id", required=True)
    s.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    s.add_argument("--user")
    s.add_argument("--assigned-to")
    s.set_defaults(fn=cmd_view)

    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252; LLM text may not fit
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(a.fn(a))
