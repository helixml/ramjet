#!/usr/bin/env python3
"""Controlled correctness, quality, and performance benchmark for NemoChonk.

Designed to run wrapped inside bench/node06_gpu_guard.py against an isolated
direct vLLM endpoint (e.g. http://127.0.0.1:8073). Measures:
  - Hard correctness smoke (plain text, streaming, reasoning separation,
    auto & required tool calls)
  - Fixed 10-question greedy quality/reasoning parity set (exact objective check)
  - c1 single-stream decode (3 runs, fresh salts, 512 out tokens)
  - c4, c8, c16 concurrent decode (fresh salts, 256 out tokens)
  - Cold prefill at 1.6K, 16K, and 64K tokens (fresh salts, 16 out tokens)
  - Exact native Prometheus delta reconciliation per cell (requests, gen tokens,
    MTP acceptance per position, step latency, preemptions, KV peak)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw_error": raw[:500]}
        return err.code, body, time.perf_counter() - t0


def stream_chat(
    base_url: str,
    payload: dict[str, Any],
    timeout: float = 300.0,
) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    first_content_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c or r:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    if c and first_content_t is None:
                        first_content_t = now - t0
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
        wall = time.perf_counter() - t0
        return {
            "ok": True,
            "status": 200,
            "wall_s": wall,
            "ttft_s": ttft,
            "first_content_s": first_content_t,
            "chunks": chunks,
            "usage": usage or {},
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
        }
    except urllib.error.HTTPError as err:
        return {
            "ok": False,
            "status": err.code,
            "wall_s": time.perf_counter() - t0,
            "error": err.read().decode("utf-8", errors="replace")[:300],
        }
    except Exception as err:
        return {
            "ok": False,
            "status": 0,
            "wall_s": time.perf_counter() - t0,
            "error": repr(err),
        }


METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+eE0-9.]+|NaN|Inf)$")


def scrape_metrics(base_url: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=15.0) as resp:
        text = resp.read().decode("utf-8")
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = METRIC_RE.match(line)
        if not m:
            continue
        name, labels, val_s = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(val_s)
        except ValueError:
            continue
        if name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            pm = re.search(r'position="(\d+)"', labels)
            if pm:
                out[f"spec_pos_{pm.group(1)}"] = val
        elif name in {
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
            "vllm:num_preemptions_total",
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:e2e_request_latency_seconds_count",
            "vllm:e2e_request_latency_seconds_sum",
            "vllm:inter_token_latency_seconds_count",
            "vllm:inter_token_latency_seconds_sum",
            "vllm:time_to_first_token_seconds_count",
            "vllm:time_to_first_token_seconds_sum",
            "vllm:request_prefill_time_seconds_sum",
            "vllm:request_decode_time_seconds_sum",
            "vllm:request_queue_time_seconds_sum",
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:kv_cache_usage_perc",
        }:
            out[name] = val
    return out


def metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    def d(key: str) -> float:
        return after.get(key, 0.0) - before.get(key, 0.0)

    drafts = d("vllm:spec_decode_num_drafts_total")
    draft_toks = d("vllm:spec_decode_num_draft_tokens_total")
    accepted = d("vllm:spec_decode_num_accepted_tokens_total")
    itl_cnt = d("vllm:inter_token_latency_seconds_count")
    itl_sum = d("vllm:inter_token_latency_seconds_sum")
    pos_rates: dict[str, float] = {}
    for pos in range(8):
        key = f"spec_pos_{pos}"
        if key in after:
            pos_rates[f"pos{pos}"] = round(d(key) / drafts, 4) if drafts > 0 else 0.0
    p_queries = d("vllm:prefix_cache_queries_total")
    p_hits = d("vllm:prefix_cache_hits_total")
    return {
        "native_requests": round(d("vllm:e2e_request_latency_seconds_count")),
        "native_prompt_tokens": round(d("vllm:prompt_tokens_total")),
        "native_gen_tokens": round(d("vllm:generation_tokens_total")),
        "native_preemptions": round(d("vllm:num_preemptions_total")),
        "prefix_cache_hit_pct": round((p_hits / p_queries) * 100.0, 2) if p_queries > 0 else None,
        "mtp_drafts": round(drafts),
        "mtp_mean_accept_len": round(1.0 + accepted / drafts, 3) if drafts > 0 else None,
        "mtp_accept_rate": round(accepted / draft_toks, 4) if draft_toks > 0 else None,
        "mtp_pos_rates": pos_rates,
        "native_step_ms": round((itl_sum / itl_cnt) * 1000.0, 2) if itl_cnt > 0 else None,
    }


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return s[idx]


def run_correctness_smoke(base_url: str, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    # 1. Plain text without tools (must never 500 on grammar)
    for idx in range(3):
        salt = secrets.token_hex(6)
        status, body, wall = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"[{salt}] Reply with the single word: PONG"}],
                "max_tokens": 128,
                "temperature": 0,
            },
        )
        msg = (body.get("choices") or [{}])[0].get("message", {}) if status == 200 else {}
        content = (msg.get("content") or "").strip()
        checks.append({
            "name": f"plain_text_{idx}",
            "ok": status == 200 and "PONG" in content.upper(),
            "status": status,
            "wall_s": round(wall, 3),
            "has_reasoning": bool(msg.get("reasoning_content") or msg.get("reasoning")),
            "content_len": len(content),
        })

    # 2. Streaming reasoning + content separation
    salt = secrets.token_hex(6)
    res = stream_chat(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": f"[{salt}] Compute 17 * 23 and give only the integer answer."}],
            "max_tokens": 256,
            "temperature": 0,
        },
    )
    checks.append({
        "name": "stream_reasoning_math",
        "ok": res["ok"] and "391" in res.get("content", ""),
        "status": res["status"],
        "ttft_s": round(res["ttft_s"], 4) if res.get("ttft_s") is not None else None,
        "has_reasoning": bool(res.get("reasoning")),
        "usage": res.get("usage"),
    })

    # 3. Auto & required tool call
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        }
    ]
    for mode in ("auto", "required"):
        salt = secrets.token_hex(6)
        status, body, wall = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"[{salt}] Check the weather in Tokyo in celsius using the tool."}],
                "tools": tools,
                "tool_choice": mode,
                "max_tokens": 256,
                "temperature": 0,
            },
        )
        msg = (body.get("choices") or [{}])[0].get("message", {}) if status == 200 else {}
        tcs = msg.get("tool_calls") or []
        valid_tc = False
        if tcs:
            fn = tcs[0].get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                valid_tc = fn.get("name") == "get_weather" and "tokyo" in str(args.get("city", "")).lower()
            except json.JSONDecodeError:
                valid_tc = False
        checks.append({
            "name": f"tool_call_{mode}",
            "ok": status == 200 and valid_tc,
            "status": status,
            "wall_s": round(wall, 3),
            "tool_calls_count": len(tcs),
        })

    passed = sum(1 for c in checks if c["ok"])
    return {"passed": passed, "total": len(checks), "all_ok": passed == len(checks), "checks": checks}


QUALITY_ITEMS: list[tuple[str, str, str]] = [
    ("arith_1", "What is 347 * 89? End with FINAL: <integer>", "30883"),
    ("arith_2", "What is 1024 * 768 - 12345? End with FINAL: <integer>", "774087"),
    ("mod_1", "What is (2^20) mod 97? End with FINAL: <integer>", "6"),
    ("seq_1", "Sum of integers from 1 to 100 inclusive? End with FINAL: <integer>", "5050"),
    ("word_1", "A train leaves at 09:15 going 80 km/h for 2 hours 45 minutes. How many km does it travel? End with FINAL: <integer>", "220"),
    ("logic_1", "If all blops are zigs and no zigs are flims, can any blop be a flim? Answer YES or NO. End with FINAL: <YES|NO>", "NO"),
    ("code_1", "In Python, what does `len({x % 7 for x in range(100)})` evaluate to? End with FINAL: <integer>", "7"),
    ("code_2", "In Python, what does `sum(i*i for i in range(1, 6))` evaluate to? End with FINAL: <integer>", "55"),
    ("hex_1", "Convert hexadecimal 0x2A3 to decimal. End with FINAL: <integer>", "675"),
    ("prime_1", "What is the 15th prime number (where 2 is the 1st)? End with FINAL: <integer>", "47"),
]


def run_quality_suite(base_url: str, model: str) -> dict[str, Any]:
    salt = secrets.token_hex(6)
    results = []
    for qid, prompt, expected in QUALITY_ITEMS:
        status, body, wall = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"[eval-{salt}] {prompt}"}],
                "max_tokens": 512,
                "temperature": 0,
            },
        )
        msg = (body.get("choices") or [{}])[0].get("message", {}) if status == 200 else {}
        text = (msg.get("content") or "").strip()
        m = re.findall(r"FINAL:\s*([A-Za-z0-9_-]+)", text, flags=re.IGNORECASE)
        got = m[-1].upper() if m else ""
        ok = status == 200 and got == expected.upper()
        results.append({"id": qid, "ok": ok, "status": status, "expected": expected, "got": got, "wall_s": round(wall, 3)})
    passed = sum(1 for r in results if r["ok"])
    return {"passed": passed, "total": len(results), "score_pct": round(100.0 * passed / len(results), 1), "items": results}


CODE_PROMPT_TEMPLATE = (
    "Session {salt}-{idx}. Write a thorough, self-contained Rust implementation of a lock-free "
    "ring buffer with atomic head/tail indices, cache-line padding, push/pop methods, capacity "
    "power-of-two enforcement, and comprehensive unit tests covering wrap-around and full/empty "
    "edge cases. Include brief inline comments explaining memory ordering choices."
)


def make_padded_prompt(salt: str, target_tokens: int) -> str:
    # ~1 token per ~4 chars for structured prose/code lines; repeat varied numbered lines
    # so the tokenizer doesn't collapse into trivial single tokens.
    lines = [f"Context header salt={salt}. Read the following numbered log entries carefully:"]
    # Roughly 14 tokens per line
    n_lines = max(1, (target_tokens - 60) // 14)
    for i in range(n_lines):
        lines.append(f"row_{i:06d}: svc=router-{i%17} lat_ms={(i*37)%997} status=ok shard={i%64} key={salt[:4]}{i%1000}")
    lines.append(f"Question: What is the salt value at the top and the final row number (row_{n_lines-1:06d})? Reply in one short sentence.")
    return "\n".join(lines)


def run_decode_cell(
    base_url: str,
    model: str,
    concurrency: int,
    runs: int,
    max_tokens: int,
    shared_prefix_tokens: int = 0,
) -> dict[str, Any]:
    salt = secrets.token_hex(6)
    shared_prefix = make_padded_prompt(salt, shared_prefix_tokens) if shared_prefix_tokens > 0 else ""

    before = scrape_metrics(base_url)
    t_cell_start = time.perf_counter()

    def one(req_idx: int) -> dict[str, Any]:
        if shared_prefix:
            prompt = f"{shared_prefix}\n\nRequest #{req_idx} ({salt}): Write a concise Python LRU cache class with O(1) get/put and unit tests."
        else:
            prompt = CODE_PROMPT_TEMPLATE.format(salt=salt, idx=req_idx)
        return stream_chat(
            base_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
            },
        )

    all_res: list[dict[str, Any]] = []
    if concurrency == 1:
        for i in range(runs):
            all_res.append(one(i))
    else:
        total_reqs = concurrency * runs
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(one, i) for i in range(total_reqs)]
            for f in concurrent.futures.as_completed(futs):
                all_res.append(f.result())

    cell_wall = time.perf_counter() - t_cell_start
    after = scrape_metrics(base_url)
    delta = metrics_delta(before, after)

    ok_res = [r for r in all_res if r["ok"]]
    client_gen = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in ok_res)
    client_prompt = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in ok_res)
    ttfts = [r["ttft_s"] for r in ok_res if r.get("ttft_s") is not None]
    per_stream_tps = []
    for r in ok_res:
        comp = (r.get("usage") or {}).get("completion_tokens", 0)
        ttft = r.get("ttft_s") or 0.0
        dec_s = max(1e-6, r["wall_s"] - ttft)
        if comp > 1:
            per_stream_tps.append((comp - 1) / dec_s)

    return {
        "salt": salt,
        "concurrency": concurrency,
        "requests_ok": len(ok_res),
        "requests_total": len(all_res),
        "wall_s": round(cell_wall, 3),
        "client_prompt_tokens": client_prompt,
        "client_gen_tokens": client_gen,
        "agg_gen_tps": round(client_gen / cell_wall, 2) if cell_wall > 0 else 0.0,
        "stream_decode_tps_median": round(statistics.median(per_stream_tps), 2) if per_stream_tps else None,
        "stream_decode_tps_mean": round(statistics.mean(per_stream_tps), 2) if per_stream_tps else None,
        "ttft_p50_ms": round(percentile(ttfts, 50) * 1000.0, 1) if ttfts else None,
        "ttft_p95_ms": round(percentile(ttfts, 95) * 1000.0, 1) if ttfts else None,
        "reconciled_requests": len(ok_res) == delta["native_requests"],
        "reconciled_gen_tokens": abs(client_gen - delta["native_gen_tokens"]) <= len(ok_res),
        "native": delta,
    }


def run_prefill_cell(base_url: str, model: str, target_tokens: int) -> dict[str, Any]:
    salt = secrets.token_hex(6)
    prompt = make_padded_prompt(salt, target_tokens)
    before = scrape_metrics(base_url)
    res = stream_chat(
        base_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 16,
            "temperature": 0,
        },
    )
    after = scrape_metrics(base_url)
    delta = metrics_delta(before, after)
    ptoks = (res.get("usage") or {}).get("prompt_tokens", 0)
    ttft = res.get("ttft_s")
    return {
        "salt": salt,
        "target_tokens": target_tokens,
        "ok": res["ok"],
        "prompt_tokens": ptoks,
        "ttft_ms": round(ttft * 1000.0, 1) if ttft is not None else None,
        "prefill_tps": round(ptoks / ttft, 1) if (ttft and ttft > 0 and ptoks > 0) else None,
        "reconciled": res["ok"] and delta["native_requests"] == 1,
        "native": delta,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8073")
    ap.add_argument("--model", default="nemochonk-nano-95b-preview")
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--quick", action="store_true", help="c1, c4, c8 + 1.6K/16K prefill only")
    args = ap.parse_args()

    # Preflight: ensure isolated engine is idle before benchmarking
    pre = scrape_metrics(args.url)
    if pre.get("vllm:num_requests_running", 0.0) > 0 or pre.get("vllm:num_requests_waiting", 0.0) > 0:
        print(f"ABORT: engine {args.url} is not idle (running={pre.get('vllm:num_requests_running')}, waiting={pre.get('vllm:num_requests_waiting')})", file=sys.stderr)
        return 2

    out: dict[str, Any] = {
        "label": args.label,
        "url": args.url,
        "model": args.model,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print(f"[{args.label}] 1/4 correctness smoke...", flush=True)
    out["correctness"] = run_correctness_smoke(args.url, args.model)
    print(f"  correctness: {out['correctness']['passed']}/{out['correctness']['total']}", flush=True)

    if not args.skip_quality:
        print(f"[{args.label}] 2/4 quality parity suite (10 objective items)...", flush=True)
        out["quality"] = run_quality_suite(args.url, args.model)
        print(f"  quality: {out['quality']['passed']}/{out['quality']['total']} ({out['quality']['score_pct']}%)", flush=True)

    print(f"[{args.label}] 3/4 decode cells...", flush=True)
    decode: dict[str, Any] = {}
    decode["c1_512"] = run_decode_cell(args.url, args.model, concurrency=1, runs=3, max_tokens=512)
    print(f"  c1: stream={decode['c1_512']['stream_decode_tps_median']} tok/s, ttft_p50={decode['c1_512']['ttft_p50_ms']}ms, mtp={decode['c1_512']['native']['mtp_mean_accept_len']}, step={decode['c1_512']['native']['native_step_ms']}ms", flush=True)

    for conc in ((4, 8) if args.quick else (4, 8, 16)):
        key = f"c{conc}_256"
        decode[key] = run_decode_cell(args.url, args.model, concurrency=conc, runs=1, max_tokens=256)
        c = decode[key]
        print(f"  {key}: agg={c['agg_gen_tps']} tok/s, stream={c['stream_decode_tps_median']} tok/s, ttft_p50={c['ttft_p50_ms']}ms, mtp={c['native']['mtp_mean_accept_len']}", flush=True)
    out["decode"] = decode

    print(f"[{args.label}] 4/4 cold prefill cells...", flush=True)
    prefill: dict[str, Any] = {}
    for toks in ((1600, 16000) if args.quick else (1600, 16000, 64000)):
        key = f"prefill_{toks}"
        prefill[key] = run_prefill_cell(args.url, args.model, toks)
        p = prefill[key]
        print(f"  {key} (actual={p['prompt_tokens']}): ttft={p['ttft_ms']}ms, prefill={p['prefill_tps']} tok/s", flush=True)
    out["prefill"] = prefill

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.label}] saved -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
