#!/usr/bin/env python3
"""Measure cold prefill, warm TTFT, decode, and DSpark acceptance by context.

Usage: context_frontier.py BASE MODEL [runs]

Set BENCH_TOKEN (or VLLM_API_KEY). CONTEXT_TOKENS is a comma-separated target
list (default: 2000,8000,32000,64000,128000), MAX_OUTPUT_TOKENS defaults to
256. METRICS_URLS optionally lists comma-separated engine /metrics endpoints;
METRICS_URL remains a supported single-endpoint alias. Set
BENCH_IGNORE_EOS=1 when every decode sample must reach MAX_OUTPUT_TOKENS. Set
BENCH_REQUIRE_RECONCILED_SPECULATION=1 to require exact client/native request,
prompt-token, cached-prompt-token, and generation-token reconciliation. vLLM
must also expose exactly reconciled speculative-decoding counters; SGLang does
not currently publish cumulative proposed/accepted-token counters, so its
speculation field is explicitly unavailable rather than inferred from gauges.

Run this sequentially, preferably through the production router so its load
reservation protects unrelated traffic. Every cold prompt diverges at block
zero; every warm phase primes one distinct prompt before measurement.
The reported prefill rate is uncached prompt tokens / TTFT, so it includes
request/scheduler and first-token overhead and is intentionally labelled an
effective rate rather than kernel throughput.
"""

import json
import math
import os
import statistics
import sys
import time
import urllib.request

from engine_metrics import metric_value, speculative_delta, workload_values


BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TOKEN = os.environ.get("BENCH_TOKEN") or os.environ.get("VLLM_API_KEY")
TARGETS = [
    int(value.strip())
    for value in os.environ.get(
        "CONTEXT_TOKENS", "2000,8000,32000,64000,128000"
    ).split(",")
    if value.strip()
]
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "256"))
IGNORE_EOS = os.environ.get("BENCH_IGNORE_EOS", "0")
METRICS_URLS = [
    value.strip()
    for value in os.environ.get("METRICS_URLS", os.environ.get("METRICS_URL", "")).split(",")
    if value.strip()
]
SALT = os.environ.get("SALT") or str(time.time_ns())
TIMEOUT = float(os.environ.get("BENCH_TIMEOUT", "900"))
SPEC_MODE = os.environ.get("BENCH_SPEC_MODE", "enabled").strip().lower()
REQUIRE_RECONCILED = os.environ.get(
    "BENCH_REQUIRE_RECONCILED_SPECULATION", "0"
)

if not TOKEN:
    raise SystemExit("set BENCH_TOKEN or VLLM_API_KEY")
if SPEC_MODE not in {"enabled", "disabled"}:
    raise SystemExit("BENCH_SPEC_MODE must be enabled or disabled")
if RUNS <= 0 or MAX_OUTPUT_TOKENS <= 1 or not TARGETS or min(TARGETS) <= 0:
    raise SystemExit("runs and contexts must be positive; MAX_OUTPUT_TOKENS must exceed 1")
if REQUIRE_RECONCILED not in {"0", "1"}:
    raise SystemExit("BENCH_REQUIRE_RECONCILED_SPECULATION must be 0 or 1")
REQUIRE_RECONCILED = REQUIRE_RECONCILED == "1"
if IGNORE_EOS not in {"0", "1"}:
    raise SystemExit("BENCH_IGNORE_EOS must be 0 or 1")
IGNORE_EOS = IGNORE_EOS == "1"
if REQUIRE_RECONCILED and not METRICS_URLS:
    raise SystemExit(
        "BENCH_REQUIRE_RECONCILED_SPECULATION=1 requires METRICS_URLS or METRICS_URL"
    )

FILLER = (
    "The subsystem records each transaction in an append-only ledger and "
    "reconciles the balance against the upstream snapshot on every commit. "
)
VLLM_SPEC_METRICS = {
    "draft_steps": "vllm:spec_decode_num_drafts_total",
    "proposed_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    return values[math.ceil(fraction * len(values)) - 1]


def median(values, digits=1):
    values = [value for value in values if value is not None]
    return round(statistics.median(values), digits) if values else None


def generated(delta):
    return bool(
        delta.get("content")
        or delta.get("reasoning")
        or delta.get("reasoning_content")
        or delta.get("tool_calls")
    )


def build_prompt(target_tokens, namespace):
    # The target is approximate; the engine's usage block is authoritative.
    return (
        f"[context frontier {SALT}/{namespace}] Summarize this ledger in one sentence.\n\n"
        + FILLER * max(1, round(target_tokens / 22))
    )


def request(prompt, max_tokens=MAX_OUTPUT_TOKENS):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": IGNORE_EOS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    endpoint = BASE + "/chat/completions" if BASE.endswith("/v1") else BASE + "/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + TOKEN,
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    first = last = None
    prompt_tokens = cached_tokens = completion_tokens = 0
    finish_reason = None
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
            route = response.headers.get("X-Ramjet-Upstream")
            for raw in response:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                event = json.loads(payload)
                choices = event.get("choices") or []
                if choices:
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if generated(choice.get("delta") or {}):
                        now = time.perf_counter()
                        first = first or now
                        last = now
                usage = event.get("usage") or {}
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = usage["prompt_tokens"]
                if usage.get("completion_tokens") is not None:
                    completion_tokens = usage["completion_tokens"]
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cached_tokens = details["cached_tokens"]
        ended = time.perf_counter()
        if first is None or prompt_tokens <= 0 or completion_tokens <= 0:
            raise RuntimeError("response omitted generated tokens or final usage")
        decode_tokens = max(0, completion_tokens - 1)
        decode_seconds = last - first if last and last > first else None
        return {
            "ok": True,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens or 0,
            "completion_tokens": completion_tokens,
            "finish_reason": finish_reason,
            "route": route,
            "ttft_ms": (first - started) * 1000,
            "wall_ms": (ended - started) * 1000,
            "decode_tok_s": (
                decode_tokens / decode_seconds if decode_seconds and decode_tokens else None
            ),
        }
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def metric_snapshot():
    if not METRICS_URLS:
        return None
    try:
        snapshot = None
        for metrics_url in METRICS_URLS:
            with urllib.request.urlopen(metrics_url, timeout=30) as response:
                body = response.read().decode("utf-8", "replace")
            current = workload_values(body)
            if not current["backend"]:
                return None
            current.update(
                {
                    key: (
                        metric_value(body, name)
                        if current["backend"] == "vllm"
                        else None
                    )
                    for key, name in VLLM_SPEC_METRICS.items()
                }
            )
            if snapshot is None:
                snapshot = current
                continue
            if snapshot["backend"] != current["backend"]:
                return None
            for key in current:
                if key == "backend":
                    continue
                left, right = snapshot[key], current[key]
                snapshot[key] = None if left is None or right is None else left + right
        return snapshot
    except Exception:
        return None


def acceptance(before, after):
    if before is None or after is None:
        return None
    keys = ("draft_steps", "proposed_tokens", "accepted_tokens")
    if any(before.get(key) is None or after.get(key) is None for key in keys):
        return None
    delta = {key: after[key] - before[key] for key in keys}
    if min(delta.values()) < 0 or delta["proposed_tokens"] <= 0 or delta["draft_steps"] <= 0:
        return None
    return {
        "draft_steps": int(delta["draft_steps"]),
        "draft_tokens": int(delta["proposed_tokens"]),
        "accepted_tokens": int(delta["accepted_tokens"]),
        "draft_acceptance_pct": round(100 * delta["accepted_tokens"] / delta["proposed_tokens"], 1),
        "mean_accepted_per_draft": round(delta["accepted_tokens"] / delta["draft_steps"], 2),
        "effective_tokens_per_step": round(1 + delta["accepted_tokens"] / delta["draft_steps"], 2),
    }


def reconcile(samples, before, after):
    good = [sample for sample in samples if sample.get("ok")]
    client = {
        "requests": len(good),
        "prompt_tokens": sum(sample["prompt_tokens"] for sample in good),
        "cached_prompt_tokens": sum(sample["cached_tokens"] for sample in good),
        "generation_tokens": sum(sample["completion_tokens"] for sample in good),
    }
    backend = before.get("backend") if before else None
    speculative = speculative_delta(
        before,
        after,
        client["generation_tokens"],
        client["requests"],
        expected_enabled=(SPEC_MODE == "enabled") if backend == "vllm" else None,
    )
    engine = {key: None for key in client}
    if before is not None and after is not None:
        for client_key, engine_key in (
            ("requests", "finished_requests"),
            ("prompt_tokens", "prompt_tokens"),
            ("cached_prompt_tokens", "cached_prompt_tokens"),
            ("generation_tokens", "generation_tokens"),
        ):
            left = before.get(engine_key)
            right = after.get(engine_key)
            if left is not None and right is not None and right >= left:
                engine[client_key] = right - left
    matches = {
        key: None if engine[key] is None else engine[key] == client[key]
        for key in client
    }
    comparisons = tuple(matches.values())
    if backend == "vllm":
        comparisons += (speculative.get("reconciled"),)
    if any(value is False for value in comparisons):
        contaminated = True
    elif all(value is True for value in comparisons):
        contaminated = False
    else:
        contaminated = None
    return {
        "client": client,
        "engine": engine,
        "matches": matches,
        "backend": backend,
        "speculation": speculative,
        "contaminated": contaminated,
        "reconciled": contaminated is False,
    }


def summarize(samples):
    good = [sample for sample in samples if sample.get("ok")]
    errors = [sample["error"] for sample in samples if not sample.get("ok")]
    uncached_rates = [
        1000 * (sample["prompt_tokens"] - sample["cached_tokens"]) / sample["ttft_ms"]
        for sample in good
    ]
    result = {
        "requests_ok": len(good),
        "requests_failed": len(samples) - len(good),
        "prompt_tokens_median": int(statistics.median([s["prompt_tokens"] for s in good])) if good else None,
        "cached_tokens_median": int(statistics.median([s["cached_tokens"] for s in good])) if good else None,
        "ttft_ms_mean": round(statistics.mean([s["ttft_ms"] for s in good]), 1) if good else None,
        "ttft_ms_median": median([s["ttft_ms"] for s in good]),
        "ttft_ms_p95": round(percentile([s["ttft_ms"] for s in good], 0.95), 1) if good else None,
        "effective_uncached_prefill_tok_s_median": median(uncached_rates),
        "decode_tok_s_median": median([s["decode_tok_s"] for s in good]),
        "completion_tokens_median": int(statistics.median([s["completion_tokens"] for s in good])) if good else None,
        "finish_reasons": sorted({s["finish_reason"] for s in good if s["finish_reason"]}),
        "route_counts": {
            route: sum(1 for sample in good if sample.get("route") == route)
            for route in sorted({sample.get("route") for sample in good if sample.get("route") is not None})
        },
    }
    if errors:
        result["errors"] = errors
    return result


print(json.dumps({
    "event": "start",
    "base": BASE,
    "model": MODEL,
    "runs": RUNS,
    "targets": TARGETS,
    "max_output_tokens": MAX_OUTPUT_TOKENS,
    "ignore_eos": IGNORE_EOS,
    "metrics_endpoints": len(METRICS_URLS),
    "require_reconciled_speculation": REQUIRE_RECONCILED,
    "salt": SALT,
}, sort_keys=True), flush=True)

# Prime request handling and decoder graphs without warming a measured prefix.
warmup = request("Return the integer 1 and nothing else.", 16)
if not warmup.get("ok"):
    raise SystemExit("warmup failed: " + json.dumps(warmup, sort_keys=True))

failed = False
for target in TARGETS:
    cold_before = metric_snapshot()
    cold = [request(build_prompt(target, f"cold-{target}-{run}")) for run in range(RUNS)]
    cold_after = metric_snapshot()
    cold_acceptance = acceptance(cold_before, cold_after)
    cold_reconciliation = reconcile(cold, cold_before, cold_after)

    warm_prompt = build_prompt(target, f"warm-{target}")
    prime = request(warm_prompt, 16)
    warm_before = metric_snapshot()
    warm = [request(warm_prompt) for _ in range(RUNS)] if prime.get("ok") else []
    warm_after = metric_snapshot()
    warm_acceptance = acceptance(warm_before, warm_after)
    warm_reconciliation = reconcile(warm, warm_before, warm_after)

    result = {
        "event": "context",
        "target_tokens": target,
        "cold": summarize(cold),
        "warm": summarize(warm),
        "prime_ok": prime.get("ok", False),
        "cold_dspark": cold_acceptance,
        "warm_dspark": warm_acceptance,
        "cold_reconciliation": cold_reconciliation,
        "warm_reconciliation": warm_reconciliation,
    }
    if not prime.get("ok"):
        result["prime_error"] = prime.get("error")
    if result["cold"]["requests_failed"] or result["warm"]["requests_failed"] or not prime.get("ok"):
        failed = True
    if REQUIRE_RECONCILED and not (
        cold_reconciliation["reconciled"] and warm_reconciliation["reconciled"]
    ):
        result["measurement_error"] = "native_metrics_not_reconciled"
        failed = True
    print(json.dumps(result, sort_keys=True), flush=True)

raise SystemExit(1 if failed else 0)
