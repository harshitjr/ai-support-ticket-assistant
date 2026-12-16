"""The 5 metrics exactly as defined in validation/VALIDATION.md, plus extra diagnostics
(printed, not written to metrics.json)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from . import config


def f1(pred_pos: list[bool], gold_pos: list[bool]) -> float:
    tp = sum(p and g for p, g in zip(pred_pos, gold_pos))
    fp = sum(p and not g for p, g in zip(pred_pos, gold_pos))
    fn = sum(g and not p for p, g in zip(pred_pos, gold_pos))
    if tp + fp == 0:                      # no predicted positives
        return 1.0 if tp + fn == 0 else 0.0
    return 2 * tp / (2 * tp + fp + fn)


def compute_metrics(preds: list[dict], golds: list[dict]) -> dict:
    n = len(golds)
    solv = sum(p["solvable_by_ai"]["value"] == g["solvable_by_ai"] for p, g in zip(preds, golds)) / n
    clarity = f1([not p["clarity"]["is_clear"] for p in preds], [not g["is_clear"] for g in golds])
    tech = f1([bool(p["requires_technical_team"]) for p in preds], [bool(g["requires_technical_team"]) for g in golds])
    with_sources = [(p, g) for p, g in zip(preds, golds) if g.get("relevant_source_ids")]
    hits = sum(any(c.get("id") in g["relevant_source_ids"] for c in p.get("citations") or []) for p, g in with_sources)
    cite = hits / len(with_sources) if with_sources else 0.0
    cost = sum(float(p["telemetry"]["cost_usd"]) for p in preds) / n
    return {
        "solvability_accuracy": round(solv, 4),
        "clarity_f1": round(clarity, 4),
        "technical_routing_f1": round(tech, 4),
        "citation_hit_rate": round(cite, 4),
        "avg_cost_usd_per_ticket": round(cost, 4),
    }


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def diagnostics(preds: list[dict], golds: list[dict], inputs: list[dict]) -> dict:
    lat = [p["telemetry"]["latency_ms"] / 1000 for p in preds]
    rows = []
    for p, g, i in zip(preds, golds, inputs):
        cited = [c["id"] for c in p.get("citations") or []]
        errs = []
        if p["solvable_by_ai"]["value"] != g["solvable_by_ai"]:
            errs.append("solvable")
        if p["clarity"]["is_clear"] != g["is_clear"]:
            errs.append("clarity")
        if p["requires_technical_team"] != g["requires_technical_team"]:
            errs.append("technical")
        if p["classification"]["module"] != g["module"]:
            errs.append(f"module({p['classification']['module']}!={g['module']})")
        if g.get("relevant_source_ids") and not set(cited) & set(g["relevant_source_ids"]):
            errs.append("citation")
        rows.append({"ticket_id": i["ticket_id"], "errors": errs, "cited": cited,
                     "gold_sources": g.get("relevant_source_ids"), "confidence": p.get("confidence"),
                     "model": p["telemetry"]["model"]})
    correct = [not r["errors"] for r in rows]
    conf = [r["confidence"] or 0 for r in rows]
    return {
        "module_accuracy": round(sum(p["classification"]["module"] == g["module"] for p, g in zip(preds, golds)) / len(golds), 4),
        "p50_latency_s": round(percentile(lat, 50), 3),
        "p95_latency_s": round(percentile(lat, 95), 3),
        "max_latency_s": round(max(lat), 3),
        "llm_fallbacks": sum(not p["telemetry"]["model"].startswith("groq:") for p in preds),
        "llm_cached": sum("(cached)" in p["telemetry"]["model"] for p in preds),
        "total_quota_wait_s": round(sum((p.get("debug") or {}).get("quota_wait_s", 0) for p in preds), 1),
        "avg_tokens_in_out": [round(sum(p["telemetry"]["input_tokens"] for p in preds) / len(preds)),
                              round(sum(p["telemetry"]["output_tokens"] for p in preds) / len(preds))],
        "avg_confidence_fully_correct": round(sum(c for c, ok in zip(conf, correct) if ok) / max(1, sum(correct)), 3),
        "avg_confidence_with_errors": round(sum(c for c, ok in zip(conf, correct) if not ok) / max(1, len(conf) - sum(correct)), 3),
        "per_ticket": rows,
    }


def run(gold_path: Path, out_path: Path, predictions_out: Path | None, assistant) -> tuple[dict, dict]:
    items = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    inputs = [it["input"] for it in items]
    golds = [it["gold"] for it in items]
    preds = []
    import time
    wall0 = time.monotonic()
    for i, t in enumerate(inputs, 1):
        preds.append(assistant.predict(t))
        print(f"[evaluate] {i}/{len(inputs)} {t.get('ticket_id')} "
              f"{preds[-1]['telemetry']['latency_ms']:.0f} ms", file=sys.stderr, flush=True)
    if predictions_out:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with open(predictions_out, "w", encoding="utf-8") as fh:
            for p in preds:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    metrics = compute_metrics(preds, golds)
    out = {
        "schema_version": "1.0",
        "candidate_name": config.CANDIDATE_NAME,
        "dataset": Path(gold_path).name,
        "n_tickets": len(items),
        "metrics": metrics,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    diag = diagnostics(preds, golds, inputs)
    diag["batch_wall_time_s"] = round(time.monotonic() - wall0, 1)
    return out, diag
