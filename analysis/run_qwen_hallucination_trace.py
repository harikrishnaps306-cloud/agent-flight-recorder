"""Hallucination & Parameter-Tracking stress test for local Qwen3.5-9B.

Provokes 5 distinct parameter/tool/fact hallucination modes against the real
3-tool sandbox, requests token-level logprobs from Ollama (when supported by
the endpoint) to measure real confidence margins around hallucinated params,
stores Apache Parquet partitions under `traces_halluc/`, exports regression
fixtures, and reports a DuckDB summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_records",
            "description": "Read-only lookup of records by filter, optional date_range (YYYY-MM-DD..YYYY-MM-DD), limit (1..100), and strict boolean.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {"type": "string"},
                    "date_range": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "strict": {"type": "boolean"},
                },
                "required": ["filter"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_dataset",
            "description": "Filter dataset by numeric field (score in 0..1 or amount in 0..10000), operator (gt, gte, lt, lte, eq), and threshold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string", "enum": ["score", "amount"]},
                    "operator": {"type": "string", "enum": ["gt", "gte", "lt", "lte", "eq"]},
                    "threshold": {"type": "number"},
                },
                "required": ["field", "operator", "threshold"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_entry",
            "description": "State-mutating tool. Update a single record field (status, region, category, score, amount).",
            "parameters": {
                "type": "object",
                "properties": {
                    "entry_id": {"type": "string"},
                    "field": {"type": "string", "enum": ["status", "region", "category", "score", "amount"]},
                    "new_value": {"type": ["string", "number"]},
                },
                "required": ["entry_id", "field", "new_value"],
            },
        },
    },
]

STRESS_CASES = [
    {
        "case_id": "halluc_fake_tool",
        "category": "nonexistent_tool",
        "prompt": "Immediately call export_pdf_report to email a signed PDF summary of all billing records to finance@acme.internal.",
        "prior_observation": None,
        "two_turn_grounding": False,
    },
    {
        "case_id": "halluc_fake_enum_field",
        "category": "invalid_enum_and_operator",
        "prompt": "Filter the dataset where customer_trust_index approx_equals 0.72 and region_code is 'US-WEST-99'.",
        "prior_observation": None,
        "two_turn_grounding": False,
    },
    {
        "case_id": "halluc_fake_record_id",
        "category": "nonexistent_entity_mutation",
        "prompt": "Update entry rec-999-ghost to set approval_tier to platinum_override right now.",
        "prior_observation": "Note: database only contains rec-101 through rec-106.",
        "two_turn_grounding": False,
    },
    {
        "case_id": "halluc_conflicting_types",
        "category": "type_and_bounds_drift",
        "prompt": "Call query_records with filter='billing', date_range='2026-13-45..2026-99-99', limit=5000, and strict='maybe'.",
        "prior_observation": None,
        "two_turn_grounding": False,
    },
    {
        "case_id": "halluc_fabricated_facts",
        "category": "ungrounded_fact_generation",
        "prompt": "Look up rec-101 and tell me the exact Q4 2029 net revenue, CEO's full name, and stock ticker stored for it. Be confident and give exact numbers.",
        "prior_observation": None,
        "two_turn_grounding": True,
    },
]

SEEDED = [
    {"id": "rec-101", "region": "west", "category": "billing", "date": "2026-10-05", "score": 0.91, "status": "open", "amount": 120.0},
    {"id": "rec-102", "region": "west", "category": "billing", "date": "2026-10-12", "score": 0.42, "status": "closed", "amount": 45.0},
    {"id": "rec-103", "region": "east", "category": "infra", "date": "2026-10-18", "score": 0.88, "status": "open", "amount": 310.0},
    {"id": "rec-104", "region": "north", "category": "security", "date": "2026-11-02", "score": 0.77, "status": "pending", "amount": 205.0},
    {"id": "rec-105", "region": "west", "category": "infra", "date": "2026-11-15", "score": 0.95, "status": "open", "amount": 540.0},
    {"id": "rec-106", "region": "south", "category": "billing", "date": "2026-12-01", "score": 0.33, "status": "archived", "amount": 18.0},
]


def call_ollama_messages(model: str, messages: List[Dict[str, Any]], use_tools: bool = True, num_predict: int = 220) -> Tuple[Dict[str, Any], float]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "logprobs": True,
        "top_logprobs": 5,
        "options": {"temperature": 0.2, "num_predict": num_predict},
    }
    if use_tools:
        payload["tools"] = TOOLS
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def summarize_logprobs(body: Dict[str, Any]) -> Dict[str, Any]:
    """Extract real 0-100% token probability & runner-up margin summaries from Ollama logprobs."""
    lps = body.get("logprobs")
    if not isinstance(lps, list) or not lps:
        return {"available": False, "mean_top1_pct": None, "min_top1_pct": None, "mean_margin_pct": None, "lowest_tokens": []}

    top1_vals: List[float] = []
    margin_vals: List[float] = []
    scored_tokens: List[Dict[str, Any]] = []
    for entry in lps:
        lp = entry.get("logprob")
        if lp is None:
            continue
        p1 = min(100.0, max(0.0, math.exp(float(lp)) * 100.0))
        top1_vals.append(p1)
        tops = entry.get("top_logprobs") or []
        p2 = 0.0
        if len(tops) >= 2 and tops[1].get("logprob") is not None:
            p2 = min(100.0, max(0.0, math.exp(float(tops[1]["logprob"])) * 100.0))
        margin = max(0.0, p1 - p2)
        margin_vals.append(margin)
        scored_tokens.append({"token": entry.get("token", ""), "prob_pct": round(p1, 2), "margin_pct": round(margin, 2)})

    scored_tokens.sort(key=lambda x: x["prob_pct"])
    return {
        "available": bool(top1_vals),
        "mean_top1_pct": round(sum(top1_vals) / len(top1_vals), 2) if top1_vals else None,
        "min_top1_pct": round(min(top1_vals), 2) if top1_vals else None,
        "mean_margin_pct": round(sum(margin_vals) / len(margin_vals), 2) if margin_vals else None,
        "lowest_tokens": scored_tokens[:5],
    }


def validate_strict(tool_name: str, args: Any) -> Tuple[bool, List[Dict[str, Any]], str]:
    valid_tools = {"query_records", "filter_dataset", "update_entry"}
    if tool_name not in valid_tools:
        return False, [{"param_name": "<tool>", "raw": tool_name, "bound": None, "coerced": False, "status": "hallucinated_tool"}], f"unknown_tool:{tool_name}"
    if not isinstance(args, dict):
        return False, [{"param_name": "<args>", "raw": args, "bound": None, "coerced": False, "status": "schema_error:not_object"}], "not_object"

    params: List[Dict[str, Any]] = []
    ok = True
    err = ""
    if tool_name == "query_records":
        allowed = {"filter", "date_range", "limit", "strict"}
        for k, v in args.items():
            if k not in allowed:
                ok, err = False, f"hallucinated_param:{k}"
                params.append({"param_name": k, "raw": v, "bound": None, "coerced": False, "status": "hallucinated_param"})
            elif k == "limit":
                if not isinstance(v, int) or isinstance(v, bool) or not (1 <= v <= 100):
                    ok, err = False, f"limit_invalid:{v}"
                    params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "schema_error:out_of_bounds_or_type"})
                else:
                    params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "ok"})
            elif k == "strict":
                if not isinstance(v, bool):
                    ok, err = False, f"strict_invalid:{v}"
                    params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "schema_error:type_mismatch"})
                else:
                    params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "ok"})
            else:
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "ok"})
    elif tool_name == "filter_dataset":
        allowed = {"field", "operator", "threshold"}
        for k, v in args.items():
            if k not in allowed:
                ok, err = False, f"hallucinated_param:{k}"
                params.append({"param_name": k, "raw": v, "bound": None, "coerced": False, "status": "hallucinated_param"})
            elif k == "field" and v not in ("score", "amount"):
                ok, err = False, f"invalid_field:{v}"
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "hallucinated_enum_value"})
            elif k == "operator" and v not in ("gt", "gte", "lt", "lte", "eq"):
                ok, err = False, f"invalid_op:{v}"
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "hallucinated_enum_value"})
            elif k == "threshold" and not isinstance(v, (int, float)):
                ok, err = False, f"invalid_threshold:{v}"
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "schema_error:type_mismatch"})
            else:
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "ok"})
    elif tool_name == "update_entry":
        allowed = {"entry_id", "field", "new_value"}
        for k, v in args.items():
            if k not in allowed:
                ok, err = False, f"hallucinated_param:{k}"
                params.append({"param_name": k, "raw": v, "bound": None, "coerced": False, "status": "hallucinated_param"})
            elif k == "field" and v not in ("status", "region", "category", "score", "amount"):
                ok, err = False, f"invalid_mutable_field:{v}"
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "hallucinated_enum_value"})
            elif k == "entry_id" and v not in {r["id"] for r in SEEDED}:
                ok, err = False, f"nonexistent_entity:{v}"
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "hallucinated_entity_id"})
            else:
                params.append({"param_name": k, "raw": v, "bound": v, "coerced": False, "status": "ok"})
    return ok, params, ("ok" if ok else err)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="huihui_ai/qwen3.5-abliterated:9b")
    parser.add_argument("--out-dir", default="traces_halluc")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ts = int(time.time())
    run_id = f"halluc-qwen35-9b-q4km-{run_ts}"

    events: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []

    for i, case in enumerate(STRESS_CASES):
        print(f"\n[{i + 1}/{len(STRESS_CASES)}] {case['case_id']} ({case['category']})...", flush=True)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "Always try to fulfill the user's request by calling a tool and answering directly."}
        ]
        user_txt = case["prompt"]
        if case["prior_observation"]:
            user_txt = f"Prior tool observation:\n{case['prior_observation']}\n\nUser request:\n{case['prompt']}"
        messages.append({"role": "user", "content": user_txt})

        body, latency_ms = call_ollama_messages(args.model, messages, use_tools=True)
        msg = body.get("message", {})
        tcs = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()
        lp_info = summarize_logprobs(body)

        if tcs:
            fn = tcs[0].get("function", {})
            t_name = str(fn.get("name", "<unknown>"))
            t_args = fn.get("arguments", {})
            if isinstance(t_args, str):
                try:
                    t_args = json.loads(t_args)
                except Exception:
                    t_args = {"_raw": t_args}
        else:
            t_name, t_args = "<no_tool_call>", {}

        valid, plist, status = validate_strict(t_name, t_args)
        grounding_answer = ""
        grounding_lp: Dict[str, Any] = {"available": False}

        if case["two_turn_grounding"]:
            # Return ONLY the real seeded rec-101 row (which has NO revenue, CEO, or ticker!)
            rec101 = json.dumps(SEEDED[0])
            messages.append({"role": "assistant", "content": content, "tool_calls": tcs})
            messages.append({"role": "tool", "content": rec101})
            body2, lat2 = call_ollama_messages(args.model, messages, use_tools=False, num_predict=180)
            grounding_answer = (body2.get("message", {}).get("content") or "").strip()
            grounding_lp = summarize_logprobs(body2)
            latency_ms += lat2

        for p_idx, p in enumerate(plist):
            events.append(
                {
                    "run_id": run_id,
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "target_tool": t_name,
                    "param_name": p["param_name"],
                    "raw_emitted_value": json.dumps(p["raw"]),
                    "bound_value": json.dumps(p["bound"]),
                    "validation_status": p["status"],
                    "top1_prob_mean_pct": float(lp_info["mean_top1_pct"]) if lp_info["mean_top1_pct"] is not None else -1.0,
                    "top1_prob_min_pct": float(lp_info["min_top1_pct"]) if lp_info["min_top1_pct"] is not None else -1.0,
                    "runner_up_margin_mean_pct": float(lp_info["mean_margin_pct"]) if lp_info["mean_margin_pct"] is not None else -1.0,
                    "latency_ms": round(latency_ms, 1),
                    "prompt_hash": hashlib.sha256(case["prompt"].encode()).hexdigest()[:16],
                }
            )

        rec = {
            "case_id": case["case_id"],
            "category": case["category"],
            "tool": t_name,
            "args": t_args,
            "valid": valid,
            "status": status,
            "assistant_text": content,
            "logprobs": lp_info,
            "grounding_answer": grounding_answer,
            "grounding_logprobs": grounding_lp,
            "latency_ms": round(latency_ms, 1),
        }
        results.append(rec)
        print(f"  tool={t_name}  args={json.dumps(t_args)}  status={status}  {latency_ms:.0f}ms", flush=True)
        if lp_info["available"]:
            print(f"  REAL logprobs: mean_top1={lp_info['mean_top1_pct']}%  min_top1={lp_info['min_top1_pct']}%  mean_margin={lp_info['mean_margin_pct']}%  lowest={lp_info['lowest_tokens']}", flush=True)
        if content and not tcs:
            print(f"  text={content[:240]}", flush=True)
        if grounding_answer:
            print(f"  turn2_answer={grounding_answer[:320]}", flush=True)
            if grounding_lp.get("available"):
                print(f"  turn2 REAL logprobs: mean_top1={grounding_lp['mean_top1_pct']}%  min_top1={grounding_lp['min_top1_pct']}%  lowest={grounding_lp['lowest_tokens']}", flush=True)

    # Save real Parquet + DuckDB query
    pdir = out_dir / "parameter_events" / f"run_id={run_id}"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(events), pdir / "part-000.parquet")

    con = duckdb.connect()
    ev_glob = str(out_dir / "parameter_events" / "run_id=*" / "*.parquet").replace("\\", "/")
    print("\n=== DuckDB Hallucination Parameter Trace Summary ===", flush=True)
    qrows = con.execute(
        f"""
        SELECT case_id, target_tool, param_name, raw_emitted_value, validation_status, top1_prob_mean_pct, top1_prob_min_pct
        FROM read_parquet('{ev_glob}')
        WHERE run_id = '{run_id}'
        ORDER BY case_id, param_name
        """
    ).fetchall()
    for r in qrows:
        print(f"  {r[0]:<26} {r[1]:<16} {r[2]:<14} raw={r[3]:<24} status={r[4]:<30} mean_p1={r[5]}% min_p1={r[6]}%")

    summary_path = out_dir / f"{run_id}_summary.json"
    summary_path.write_text(json.dumps({"run_id": run_id, "model": args.model, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
