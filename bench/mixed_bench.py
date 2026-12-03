#!/usr/bin/env python3
"""Measure cold-prefill interference with active decoder streams.

Usage: mixed_bench.py BASE MODEL [prefill_tokens] [decoders] [decode_tokens] [runs]

Set BENCH_TOKEN (or VLLM_API_KEY). Each measured run starts one cache-busted
long prefill and DECODERS short-prompt streams. MIXED_ORDER is `prefill-first`
(default) or `decode-first`; the latter waits until every decoder has emitted a
token before admitting the prefill. MIXED_LEAD_MS (default 50) is the delay
after the leading class is ready/started. The JSON result reports prefill TTFT
and decoder TTFT/throughput separately; input and output tokens are deliberately
not combined into one misleading tokens/s number.

METRICS_URLS optionally lists comma-separated engine /metrics endpoints;
METRICS_URL remains a supported single-endpoint alias. Set
BENCH_REQUIRE_RECONCILED_SPECULATION=1 to require exact client/native request,
prompt-token, generation-token, zero-preemption, and speculative-decoding
reconciliation.
BENCH_REQUIRE_RECONCILED_USAGE=1 checks requests and reported usage against
native vLLM or SGLang counters even when speculative counters are unavailable.
Decoder gaps measure time between payload-bearing SSE events. The overlap
subset counts gaps that intersect the long request's start-to-first-delta
interval as seen by the client.
"""

import json
import math
import os
import statistics
import sys
import threading
import time
import urllib.request

from engine_metrics import (
    GAUGES,
    aggregate_deltas,
    delta as metric_delta,
    fetch as metric_fetch,
    fetch_speculative,
    fetch_workload,
    speculative_delta,
)


BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
PREFILL_TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 32000
DECODERS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
DECODE_TOKENS = int(sys.argv[5]) if len(sys.argv) > 5 else 512
RUNS = int(sys.argv[6]) if len(sys.argv) > 6 else 3
TOKEN = os.environ.get("BENCH_TOKEN") or os.environ.get("VLLM_API_KEY")
LEAD_SECONDS = float(os.environ.get("MIXED_LEAD_MS", "50")) / 1000
ORDER = os.environ.get("MIXED_ORDER", "prefill-first")
SALT = os.environ.get("SALT") or str(time.time_ns())
METRICS_URLS = [
    value.strip()
    for value in os.environ.get(
        "METRICS_URLS", os.environ.get("METRICS_URL", "")
    ).split(",")
    if value.strip()
]
METRICS_INTERVAL = float(os.environ.get("METRICS_INTERVAL", "0.25"))
SPEC_MODE = os.environ.get("BENCH_SPEC_MODE", "enabled").strip().lower()
REQUIRE_RECONCILED = os.environ.get(
    "BENCH_REQUIRE_RECONCILED_SPECULATION", "0"
)
REQUIRE_USAGE = os.environ.get("BENCH_REQUIRE_RECONCILED_USAGE", "0")
if not TOKEN:
    raise SystemExit("set BENCH_TOKEN or VLLM_API_KEY")
if min(PREFILL_TOKENS, DECODERS, DECODE_TOKENS, RUNS) <= 0:
    raise SystemExit("prefill_tokens, decoders, decode_tokens, and runs must be positive")
if ORDER not in ("prefill-first", "decode-first"):
    raise SystemExit("MIXED_ORDER must be prefill-first or decode-first")
if SPEC_MODE not in {"enabled", "disabled"}:
    raise SystemExit("BENCH_SPEC_MODE must be enabled or disabled")
if REQUIRE_RECONCILED not in {"0", "1"}:
    raise SystemExit("BENCH_REQUIRE_RECONCILED_SPECULATION must be 0 or 1")
if REQUIRE_USAGE not in {"0", "1"}:
    raise SystemExit("BENCH_REQUIRE_RECONCILED_USAGE must be 0 or 1")
REQUIRE_USAGE = REQUIRE_USAGE == "1"
if REQUIRE_USAGE and not METRICS_URLS:
    raise SystemExit("BENCH_REQUIRE_RECONCILED_USAGE=1 requires METRICS_URLS or METRICS_URL")
REQUIRE_RECONCILED = REQUIRE_RECONCILED == "1"
if REQUIRE_RECONCILED and not METRICS_URLS:
    raise SystemExit(
        "BENCH_REQUIRE_RECONCILED_SPECULATION=1 requires METRICS_URLS or METRICS_URL"
    )

CODE_PROMPT = (
    "Write a complete, production-quality Python module that implements a "
    "thread-safe LRU cache with TTL expiry. Include the full class with type "
    "hints, mapping methods, a background sweeper thread, explicit locking, "
    "statistics, and pytest tests. Output only code."
)
FILLER = (
    "The subsystem records each transaction in an append-only ledger and "
    "reconciles the balance against the upstream snapshot on every commit. "
)


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    return values[math.ceil(fraction * len(values)) - 1]


def generated(delta):
    return bool(
        delta.get("content")
        or delta.get("reasoning")
        or delta.get("reasoning_content")
        or delta.get("tool_calls")
    )


def stream_request(kind, prompt, max_tokens, output, key, first_event=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + TOKEN,
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    first = last = None
    arrivals = []
    prompt_tokens = cached_tokens = completion_tokens = 0
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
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
                if choices and generated(choices[0].get("delta") or {}):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    if kind == "decode":
                        arrivals.append(now)
                    if first_event is not None:
                        first_event.set()
                usage = event.get("usage") or {}
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = usage["prompt_tokens"]
                if usage.get("completion_tokens") is not None:
                    completion_tokens = usage["completion_tokens"]
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cached_tokens = details["cached_tokens"]
        ended = time.perf_counter()
        ok = first is not None and prompt_tokens > 0 and completion_tokens > 0
        output[key] = {
            "ok": ok,
            "kind": kind,
            "started": started,
            "ended": ended,
            "ttft": first - started if first else None,
            "decode_seconds": last - first if first and last and last > first else None,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "route": route,
            "arrivals": arrivals,
        }
        if not ok:
            output[key]["error"] = "missing_generated_output_or_usage"
    except Exception as error:
        output[key] = {
            "ok": False,
            "kind": kind,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        if first_event is not None:
            first_event.set()


def prefill_prompt(namespace, target_tokens=PREFILL_TOKENS):
    return (
        f"[mixed trace {SALT}/{namespace}] Summarize this ledger in one sentence.\n\n"
        + FILLER * max(1, round(target_tokens / 22))
    )


def run_mixed(run):
    output = {}
    first_events = [threading.Event() for _ in range(DECODERS)]
    prefill = threading.Thread(
        target=stream_request,
        args=("prefill", prefill_prompt(f"run-{run}"), 32, output, "prefill"),
    )
    decoders = [
        threading.Thread(
            target=stream_request,
            args=(
                "decode",
                f"[mixed decoder {SALT}/{run}/{index}] {CODE_PROMPT}",
                DECODE_TOKENS,
                output,
                f"decode-{index}",
                first_events[index],
            ),
        )
        for index in range(DECODERS)
    ]
    if ORDER == "prefill-first":
        prefill.start()
        time.sleep(LEAD_SECONDS)
        for decoder in decoders:
            decoder.start()
    else:
        for decoder in decoders:
            decoder.start()
        deadline = time.monotonic() + 120
        for event in first_events:
            event.wait(max(0, deadline - time.monotonic()))
        time.sleep(LEAD_SECONDS)
        prefill.start()
    prefill.join()
    for decoder in decoders:
        decoder.join()
    return output


def combine_speculative_snapshots(snapshots):
    if not snapshots:
        return None
    result = {}
    for key in snapshots[0]:
        if key == "accepted_per_position":
            positions = {}
            for snapshot in snapshots:
                for position, value in (snapshot.get(key) or {}).items():
                    positions[position] = positions.get(position, 0) + value
            result[key] = positions
            continue
        values = [snapshot.get(key) for snapshot in snapshots]
        result[key] = None if any(value is None for value in values) else sum(values)
    return result


def metric_snapshot():
    if not METRICS_URLS:
        return None
    try:
        ordinary = [metric_fetch(url, timeout=30) for url in METRICS_URLS]
        speculative = [fetch_speculative(url, timeout=30) for url in METRICS_URLS]
        return ordinary, speculative
    except Exception:
        return None


def ordinary_delta(before, after):
    if before is None or after is None:
        return None
    if len(before) == len(after) == 1:
        return metric_delta(before[0], after[0])
    return aggregate_deltas(before, after)


class AggregatePeakSampler:
    """Poll aggregate gauges across one exact engine set."""

    def __init__(self, urls, interval=0.25):
        self.urls = urls
        self.interval = interval
        self.peaks = {key: None for key in GAUGES}
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if not self.urls:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 5 * self.interval))

    def _run(self):
        while not self._stop.is_set():
            try:
                snapshots = [
                    metric_fetch(url, timeout=max(1.0, 5 * self.interval))
                    for url in self.urls
                ]
                for key in GAUGES:
                    values = [snapshot[key] for snapshot in snapshots]
                    if all(value is not None for value in values):
                        # Running/waiting are box-level occupancy, while KV
                        # utilization is a per-engine fraction whose useful
                        # aggregate is the hottest engine, never their sum.
                        value = max(values) if key == "kv_cache_usage" else sum(values)
                        self.peaks[key] = (
                            value
                            if self.peaks[key] is None
                            else max(self.peaks[key], value)
                        )
            except Exception:
                pass
            self._stop.wait(self.interval)


def _snapshot_delta(before, after, key):
    if before is None or after is None:
        return None
    left, right = before.get(key), after.get(key)
    if not (
        left is not None and right is not None
        and math.isfinite(left) and math.isfinite(right) and right >= left
    ):
        return None
    return int(right - left)


def reconcile(records, engine, speculative, before_spec=None, after_spec=None):
    good = [record for record in records if record.get("ok")]
    client = {
        "requests": len(good),
        "prompt_tokens": sum(record.get("prompt_tokens", 0) for record in good),
        "generation_tokens": sum(
            record.get("completion_tokens", 0) for record in good
        ),
        "preemptions": 0,
    }
    engine_requests = (
        None if speculative is None else speculative.get("engine_finished_requests")
    )
    if engine_requests is None:
        engine_requests = _snapshot_delta(before_spec, after_spec, "finished_requests")
    engine_generation = (
        None if speculative is None else speculative.get("engine_generation_tokens")
    )
    if engine_generation is None:
        engine_generation = _snapshot_delta(before_spec, after_spec, "generation_tokens")
    engine_values = {
        "requests": engine_requests,
        "prompt_tokens": None if engine is None else engine.get("prompt_tokens"),
        "generation_tokens": engine_generation,
        "preemptions": None if engine is None else engine.get("preemptions"),
    }
    matches = {
        key: None if engine_values[key] is None else engine_values[key] == value
        for key, value in client.items()
    }
    speculation_match = (
        None if speculative is None else speculative.get("reconciled") is True
    )
    comparisons = (*matches.values(), speculation_match)
    if any(value is False for value in comparisons):
        contaminated = True
    elif all(value is True for value in comparisons):
        contaminated = False
    else:
        contaminated = None
    return {
        "client": client,
        "engine": engine_values,
        "matches": matches,
        "speculation_match": speculation_match,
        "contaminated": contaminated,
        "reconciled": contaminated is False,
    }


def usage_snapshot():
    try:
        return [fetch_workload(url, timeout=30) for url in METRICS_URLS]
    except Exception:
        return None


def reconcile_usage(records, before, after):
    good = [record for record in records if record["ok"]]
    client = {
        "finished_requests": len(good),
        "prompt_tokens": sum(record["prompt_tokens"] for record in good),
        "cached_prompt_tokens": sum(record["cached_tokens"] for record in good),
        "generation_tokens": sum(record["completion_tokens"] for record in good),
    }
    engine = dict.fromkeys(client)
    if before and after and all(
        left["backend"] is not None and left["backend"] == right["backend"]
        for left, right in zip(before, after, strict=True)
    ):
        for key in client:
            deltas = [
                _snapshot_delta(left, right, key)
                for left, right in zip(before, after, strict=True)
            ]
            if all(value is not None for value in deltas):
                engine[key] = sum(deltas)
    return {"client": client, "engine": engine, "reconciled": client == engine}


def decoder_gaps(runs):
    gaps = []
    during_prefill = []
    for run in runs:
        prefill = run["prefill"]
        for key, record in run.items():
            if not key.startswith("decode-") or not record["ok"]:
                continue
            arrivals = record["arrivals"]
            for left, right in zip(arrivals, arrivals[1:]):
                gaps.append(right - left)
                if (
                    prefill["ok"]
                    and right > prefill["started"]
                    and left < prefill["started"] + prefill["ttft"]
                ):
                    during_prefill.append(right - left)
    return gaps, during_prefill


# Prime request handling and decoder kernels without warming a measured prefix.
warmup = {}
stream_request("warmup", "Return the number 1.", 16, warmup, "warmup")
if not warmup.get("warmup", {}).get("ok"):
    raise SystemExit("warmup failed: " + json.dumps(warmup, sort_keys=True))

metrics_before = metric_snapshot()
usage_before = usage_snapshot() if REQUIRE_USAGE else None
sampler = AggregatePeakSampler(METRICS_URLS, METRICS_INTERVAL)
sampler.start()
runs = [run_mixed(run) for run in range(RUNS)]
sampler.stop()
metrics_after = metric_snapshot()
usage_after = usage_snapshot() if REQUIRE_USAGE else None
requests = [item for run in runs for item in run.values()]
errors = [item["error"] for item in requests if not item.get("ok")]
prefills = [run["prefill"] for run in runs if run.get("prefill", {}).get("ok")]
decodes = [
    item
    for run in runs
    for key, item in run.items()
    if key.startswith("decode-") and item.get("ok")
]
prefill_ttfts = [item["ttft"] for item in prefills if item.get("ttft") is not None]
decode_ttfts = [item["ttft"] for item in decodes if item.get("ttft") is not None]
decode_rates = [
    (item["completion_tokens"] - 1) / item["decode_seconds"]
    for item in decodes
    if item.get("decode_seconds") and (item.get("completion_tokens") or 0) > 1
]
aggregate_rates = []
for run in runs:
    good = [item for key, item in run.items() if key.startswith("decode-") and item.get("ok")]
    if good:
        wall = max(item["ended"] for item in good) - min(item["started"] for item in good)
        aggregate_rates.append(sum(item["completion_tokens"] for item in good) / wall)

before_ordinary, before_speculative = metrics_before or (None, None)
after_ordinary, after_speculative = metrics_after or (None, None)
engine = ordinary_delta(before_ordinary, after_ordinary)
combined_before_spec = combine_speculative_snapshots(before_speculative)
combined_after_spec = combine_speculative_snapshots(after_speculative)
speculative = speculative_delta(
    combined_before_spec,
    combined_after_spec,
    sum(item.get("completion_tokens", 0) for item in requests if item.get("ok")),
    sum(item.get("ok") is True for item in requests),
    expected_enabled=SPEC_MODE == "enabled",
)
reconciliation = reconcile(
    requests, engine, speculative, combined_before_spec, combined_after_spec
)
usage_reconciliation = reconcile_usage(requests, usage_before, usage_after) if REQUIRE_USAGE else None
gaps, prefill_gaps = decoder_gaps(runs)
run_route_relationships = []
for index, run in enumerate(runs):
    prefill_route = run.get("prefill", {}).get("route")
    decoder_routes = [
        item.get("route")
        for key, item in run.items()
        if key.startswith("decode-") and item.get("ok")
    ]
    same = sum(
        route is not None and prefill_route is not None and route == prefill_route
        for route in decoder_routes
    )
    other = sum(
        route is not None and prefill_route is not None and route != prefill_route
        for route in decoder_routes
    )
    run_route_relationships.append(
        {
            "run": index,
            "prefill_route": prefill_route,
            "decoder_same_route": same,
            "decoder_other_route": other,
            "decoder_unknown_route": len(decoder_routes) - same - other,
        }
    )

result = {
    "label": os.environ.get("SWEEP_LABEL", "mixed"),
    "base": BASE,
    "runs": RUNS,
    "prefill_target_tokens": PREFILL_TOKENS,
    "prefill_prompt_tokens": prefills[0].get("prompt_tokens") if prefills else None,
    "prefill_cached_tokens_max": max((item["cached_tokens"] for item in prefills), default=None),
    "prefill_ttft_ms_median": round(statistics.median(prefill_ttfts) * 1000, 1) if prefill_ttfts else None,
    "prefill_ttft_ms_p95": round(percentile(prefill_ttfts, 0.95) * 1000, 1) if prefill_ttfts else None,
    "decoders": DECODERS,
    "decode_max_tokens": DECODE_TOKENS,
    "decoder_requests_ok": len(decodes),
    "decoder_requests_failed": DECODERS * RUNS - len(decodes),
    "decoder_ttft_ms_median": round(statistics.median(decode_ttfts) * 1000, 1) if decode_ttfts else None,
    "decoder_ttft_ms_p95": round(percentile(decode_ttfts, 0.95) * 1000, 1) if decode_ttfts else None,
    "decoder_event_gap_samples": len(gaps),
    "decoder_event_gap_ms_p95": round(percentile(gaps, 0.95) * 1000, 1) if gaps else None,
    "decoder_event_gap_ms_max": round(max(gaps) * 1000, 1) if gaps else None,
    "decoder_prefill_overlap_gap_samples": len(prefill_gaps),
    "decoder_prefill_overlap_gap_ms_p95": (
        round(percentile(prefill_gaps, 0.95) * 1000, 1) if prefill_gaps else None
    ),
    "decoder_prefill_overlap_gap_ms_max": round(max(prefill_gaps) * 1000, 1) if prefill_gaps else None,
    "decoder_per_stream_tok_s_median": round(statistics.median(decode_rates), 1) if decode_rates else None,
    "decoder_aggregate_tok_s_median": round(statistics.median(aggregate_rates), 1) if aggregate_rates else None,
    "lead_ms": round(LEAD_SECONDS * 1000, 1),
    "order": ORDER,
    "engine_metrics_delta": engine,
    "engine_metric_peaks": sampler.peaks if METRICS_URLS else None,
    "metrics_endpoints": len(METRICS_URLS),
    "require_reconciled_speculation": REQUIRE_RECONCILED,
    "speculative": speculative,
    "reconciliation": reconciliation,
    "usage_reconciliation": usage_reconciliation,
    "prefill_route_counts": {
        route: sum(1 for item in prefills if item.get("route") == route)
        for route in sorted({item.get("route") for item in prefills if item.get("route") is not None})
    },
    "decoder_route_counts": {
        route: sum(1 for item in decodes if item.get("route") == route)
        for route in sorted({item.get("route") for item in decodes if item.get("route") is not None})
    },
    # Preserve the run-level relationship: aggregate route counts cannot show
    # whether each decoder avoided the engine handling its concurrent prefill.
    "run_route_relationships": run_route_relationships,
}
if errors:
    result["errors"] = errors
measurement_ok = not REQUIRE_RECONCILED or reconciliation["reconciled"]
if not measurement_ok:
    result["measurement_error"] = "native_metrics_not_reconciled"
elif usage_reconciliation is not None and not usage_reconciliation["reconciled"]:
    result["measurement_error"] = "native_usage_not_reconciled"
    measurement_ok = False
print(json.dumps(result, sort_keys=True))
raise SystemExit(0 if not errors and measurement_ok else 1)
