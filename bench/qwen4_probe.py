#!/usr/bin/env python3
"""Privacy-bounded Qwen4 correctness, reasoning-effort, and prefill/cache probe.

Never prints prompt or response content. Reports only HTTP status, structural
checks, token counts, timings, and reconciled native engine metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

from engine_metrics import fetch_workload, workload_delta


def post_chat(base: str, token: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    stream = bool(payload.get("stream"))
    if not stream:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                wall = time.perf_counter() - started
                return {
                    "status": resp.status,
                    "wall_s": round(wall, 4),
                    "upstream": resp.headers.get("X-Ramjet-Upstream"),
                    "body": json.loads(raw),
                }
        except urllib.error.HTTPError as err:
            wall = time.perf_counter() - started
            return {
                "status": err.code,
                "wall_s": round(wall, 4),
                "error_len": len(err.read()),
            }

    first = last = None
    prompt_tokens = cached_tokens = completion_tokens = 0
    content_chars = reasoning_chars = tool_calls = 0
    finish_reason = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            upstream = resp.headers.get("X-Ramjet-Upstream")
            for raw_line in resp:
                line = raw_line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                part = line[5:].strip()
                if not part or part == "[DONE]":
                    continue
                evt = json.loads(part)
                choices = evt.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    tc = delta.get("tool_calls") or []
                    if c or r or tc:
                        now = time.perf_counter()
                        first = first or now
                        last = now
                        content_chars += len(c)
                        reasoning_chars += len(r)
                        tool_calls += len(tc)
                usage = evt.get("usage") or {}
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = usage["prompt_tokens"]
                if usage.get("completion_tokens") is not None:
                    completion_tokens = usage["completion_tokens"]
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cached_tokens = details["cached_tokens"]
                elif usage.get("cached_tokens") is not None:
                    cached_tokens = usage["cached_tokens"]
            ended = time.perf_counter()
            ttft = (first - started) if first else None
            decode_s = (last - first) if (first and last and last > first) else None
            return {
                "status": resp.status,
                "upstream": upstream,
                "wall_s": round(ended - started, 4),
                "ttft_s": round(ttft, 4) if ttft is not None else None,
                "decode_s": round(decode_s, 4) if decode_s is not None else None,
                "tpot_ms": round(1000 * decode_s / (completion_tokens - 1), 3)
                if (decode_s and completion_tokens > 1)
                else None,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "cached_pct": round(100.0 * cached_tokens / prompt_tokens, 2)
                if prompt_tokens > 0
                else 0.0,
                "completion_tokens": completion_tokens,
                "content_chars": content_chars,
                "reasoning_chars": reasoning_chars,
                "tool_call_deltas": tool_calls,
                "finish_reason": finish_reason,
            }
    except urllib.error.HTTPError as err:
        ended = time.perf_counter()
        return {
            "status": err.code,
            "wall_s": round(ended - started, 4),
            "error_len": len(err.read()),
        }


def run_smoke(base: str, model: str, token: str) -> dict:
    results: dict = {"mode": "smoke", "model": model, "checks": {}}

    # 1. Reasoning effort matrix
    effort_results = {}
    for effort in ("high", "low", "off", "xhigh", "none", "medium"):
        r = post_chat(
            base,
            token,
            {
                "model": model,
                "messages": [{"role": "user", "content": "What is 17 * 23? Reply with the number."}],
                "max_tokens": 256,
                "temperature": 0.0,
                "reasoning_effort": effort,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        effort_results[effort] = {
            "status": r.get("status"),
            "prompt_tokens": r.get("prompt_tokens"),
            "completion_tokens": r.get("completion_tokens"),
            "reasoning_chars": r.get("reasoning_chars"),
            "content_chars": r.get("content_chars"),
            "ttft_s": r.get("ttft_s"),
            "tpot_ms": r.get("tpot_ms"),
            "finish_reason": r.get("finish_reason"),
        }
    results["checks"]["reasoning_efforts"] = effort_results

    # 2. Strict tool calling + typed args
    tools = [
        {
            "type": "function",
            "function": {
                "name": "schedule_check",
                "description": "Schedule a server health check.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                        "port": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                        "note": {"type": ["string", "null"]},
                    },
                    "required": ["host", "port", "dry_run", "note"],
                },
            },
        }
    ]
    tool_resp = post_chat(
        base,
        token,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Call schedule_check for host node06, port 8082, dry_run true, note null.",
                }
            ],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
    )
    tool_summary = {"status": tool_resp.get("status"), "wall_s": tool_resp.get("wall_s")}
    if tool_resp.get("status") == 200:
        msg = (tool_resp["body"].get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls") or []
        tool_summary["tool_call_count"] = len(tcs)
        if tcs:
            fn = tcs[0].get("function") or {}
            tool_summary["function_name_ok"] = fn.get("name") == "schedule_check"
            try:
                args = json.loads(fn.get("arguments") or "{}")
                tool_summary["args_valid_json"] = True
                tool_summary["arg_types_ok"] = (
                    args.get("host") == "node06"
                    and isinstance(args.get("port"), int)
                    and args.get("port") == 8082
                    and args.get("dry_run") is True
                    and args.get("note") is None
                )
            except json.JSONDecodeError:
                tool_summary["args_valid_json"] = False
                tool_summary["arg_types_ok"] = False

            # 3. Multi-turn tool replay
            call_id = tcs[0].get("id") or "call_1"
            replay_resp = post_chat(
                base,
                token,
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Call schedule_check for host node06, port 8082, dry_run true, note null.",
                        },
                        {
                            "role": "assistant",
                            "content": msg.get("content"),
                            "tool_calls": tcs,
                        },
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps({"ok": True, "ticket": 4242}),
                        },
                    ],
                    "tools": tools,
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                },
            )
            replay_content = (
                ((replay_resp.get("body") or {}).get("choices") or [{}])[0]
                .get("message", {})
                .get("content")
                or ""
            )
            results["checks"]["tool_replay"] = {
                "status": replay_resp.get("status"),
                "wall_s": replay_resp.get("wall_s"),
                "mentions_ticket": "4242" in replay_content,
                "usage": (replay_resp.get("body") or {}).get("usage"),
            }
    results["checks"]["tool_call"] = tool_summary
    return results


def make_salted_context(salt: str, target_tokens: int) -> str:
    # ~4 chars per token; use deterministic unique lines so no accidental cross-run cache hits
    lines = [f"SESSION_SALT={salt} TARGET_TOKENS={target_tokens}"]
    # Each line is ~18-20 tokens
    n_lines = max(16, target_tokens // 18)
    for i in range(n_lines):
        digest = hashlib.sha256(f"{salt}:{i}".encode()).hexdigest()[:16]
        lines.append(
            f"record {i:05d} shard {digest} module cache_router latency_ms {(i * 37) % 997} status ok"
        )
    return "\n".join(lines)


def run_prefill(
    base: str,
    model: str,
    token: str,
    sizes: list[int],
    salt: str,
    metrics_url: str | None,
    reasoning_effort: str,
) -> dict:
    before = fetch_workload(metrics_url, timeout=15) if metrics_url else None
    client_reqs = 0
    client_completion = 0
    rows = []
    for target_tokens in sizes:
        ctx = make_salted_context(f"{salt}-{target_tokens}", target_tokens)
        cold = post_chat(
            base,
            token,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": ctx},
                    {"role": "user", "content": "Reply with the exact SESSION_SALT value only."},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": reasoning_effort,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        warm = post_chat(
            base,
            token,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": ctx},
                    {"role": "user", "content": "Reply with the exact TARGET_TOKENS value only."},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": reasoning_effort,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        for item in (cold, warm):
            if item.get("status") == 200:
                client_reqs += 1
                client_completion += int(item.get("completion_tokens") or 0)
        cold_prefill_tps = (
            round(cold["prompt_tokens"] / cold["ttft_s"], 1)
            if cold.get("prompt_tokens") and cold.get("ttft_s")
            else None
        )
        rows.append(
            {
                "target_tokens": target_tokens,
                "cold": {**cold, "prefill_tok_s": cold_prefill_tps},
                "warm": warm,
            }
        )
    after = fetch_workload(metrics_url, timeout=15) if metrics_url else None
    reconcile = (
        workload_delta(before, after, client_completion, client_reqs)
        if metrics_url
        else None
    )
    return {
        "mode": "prefill",
        "model": model,
        "salt": salt,
        "reasoning_effort": reasoning_effort,
        "rows": rows,
        "engine_reconciliation": reconcile,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("model")
    parser.add_argument("--mode", choices=("smoke", "prefill"), required=True)
    parser.add_argument("--sizes", default="8192,32768")
    parser.add_argument("--salt", default=f"qwen4-{int(time.time())}")
    parser.add_argument("--metrics-url", default=os.environ.get("METRICS_URL"))
    parser.add_argument("--reasoning-effort", default="off")
    args = parser.parse_args()

    token = os.environ.get("BENCH_TOKEN") or os.environ.get("VLLM_API_KEY") or "qwen-local"
    if args.mode == "smoke":
        out = run_smoke(args.base, args.model, token)
    else:
        sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
        out = run_prefill(
            args.base,
            args.model,
            token,
            sizes,
            args.salt,
            args.metrics_url,
            args.reasoning_effort,
        )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
