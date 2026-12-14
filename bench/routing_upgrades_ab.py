#!/usr/bin/env python3
"""Controlled before-and-after benchmark harness for ramjet routing upgrades on node06.

Measures:
  1. Prefill saturation & hot-spot spillover (linear vs sticky_until_saturated)
  2. Per-principal prefix cache isolation (off vs principal)
  3. Compaction-boundary model routing + dark-launch shadow evaluation + adaptive latency model
  4. MachineView NVMe write endurance & Little's Law prefill time-share telemetry

Every cell uses a fresh cryptographic salt so baseline and candidate never share
cached prefixes on the GPU engines.
"""

import argparse
import concurrent.futures
import json
import os
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request


def make_text(salt: str, approx_tokens: int) -> str:
    """Deterministic prose with fixed token length across distinct 4-digit salts."""
    words = [
        "kernel", "scheduler", "radix", "kvcache", "prefill", "decode",
        "batch", "replica", "tensor", "router", "prefix", "horizon",
        "memory", "throughput", "latency", "window", "stream", "token",
        "block", "epoch", "worker", "queue", "metric", "sample",
    ]
    # Keep the unique salt ONLY at the very start so every subsequent word tokenizes identically.
    parts = [f"run {salt}: "]
    target_chars = approx_tokens * 4
    i = 0
    cur_len = len(parts[0])
    while cur_len < target_chars:
        chunk = f"{words[i % len(words)]} {words[(i * 7 + 3) % len(words)]} "
        parts.append(chunk)
        cur_len += len(chunk)
        i += 1
    return "".join(parts)


def stream_chat(base_url: str, token: str, model: str, messages: list, max_tokens: int = 48, timeout: int = 120):
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    upstream = None
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    resp_model = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        upstream = resp.headers.get("x-ramjet-upstream")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if resp_model is None and isinstance(obj.get("model"), str):
                resp_model = obj["model"]
            choices = obj.get("choices") or []
            if ttft is None and choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    ttft = time.perf_counter() - t0
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict) and details.get("cached_tokens") is not None:
                    cached_tokens = int(details["cached_tokens"])
    elapsed = time.perf_counter() - t0
    if ttft is None:
        ttft = elapsed
    return {
        "upstream": upstream,
        "model": resp_model,
        "ttft_ms": round(ttft * 1000.0, 1),
        "elapsed_ms": round(elapsed * 1000.0, 1),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
    }


def fetch_metrics(metrics_url: str) -> str:
    with urllib.request.urlopen(f"{metrics_url.rstrip('/')}/metrics", timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_json(url: str, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def run_hotspot_burst(base_url: str, token: str, model: str, concurrency: int, shared_toks: int, tail_toks: int, max_tokens: int):
    """Warm a shared prefix on one replica, then launch a concurrent cold-tail burst."""
    salt = secrets.token_hex(6)
    sys_prompt = make_text(f"sys_{salt}", shared_toks)
    # Warm turn: pins prefix on one replica.
    warm = stream_chat(
        base_url,
        token,
        model,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Acknowledge briefly."},
        ],
        max_tokens=16,
    )
    time.sleep(0.5)

    # Concurrent burst sharing sys_prompt + unique heavy uncached tails.
    t_start = time.perf_counter()
    results = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = []
        for idx in range(concurrency):
            tail = make_text(f"tail_{salt}_{idx}", tail_toks)
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Analyze segment {idx}:\n{tail}\nSummarize in one sentence."},
            ]
            futs.append(pool.submit(stream_chat, base_url, token, model, msgs, max_tokens))
        for idx, fut in enumerate(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append(f"req_{idx}: {type(exc).__name__}: {exc}")
    wall_s = time.perf_counter() - t_start

    ttfts = sorted(r["ttft_ms"] for r in results)
    elapseds = sorted(r["elapsed_ms"] for r in results)
    upstreams = {}
    for r in results:
        key = str(r["upstream"])
        upstreams[key] = upstreams.get(key, 0) + 1
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_cached = sum(r["cached_tokens"] for r in results)
    total_comp = sum(r["completion_tokens"] for r in results)
    p95_idx = min(len(ttfts) - 1, max(0, int(round(0.95 * (len(ttfts) - 1))))) if ttfts else 0
    return {
        "salt": salt,
        "warm_upstream": warm["upstream"],
        "warm_ttft_ms": warm["ttft_ms"],
        "concurrency": concurrency,
        "completed": len(results),
        "error_count": len(errors),
        "errors": errors[:8],
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else None,
        "ttft_p95_ms": ttfts[p95_idx] if ttfts else None,
        "ttft_max_ms": max(ttfts) if ttfts else None,
        "elapsed_p50_ms": round(statistics.median(elapseds), 1) if elapseds else None,
        "elapsed_max_ms": max(elapseds) if elapseds else None,
        "upstream_split": upstreams,
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "cache_hit_pct": round(100.0 * total_cached / total_prompt, 2) if total_prompt else 0.0,
        "completion_tokens": total_comp,
        "effective_prompt_tps": round(total_prompt / wall_s, 1) if wall_s > 0 else 0.0,
        "effective_gen_tps": round(total_comp / wall_s, 1) if wall_s > 0 else 0.0,
    }


def run_tenant_isolation(base_url: str, token_a: str, token_b: str, model: str, prefix_toks: int):
    """Verify whether Token B inherits Token A's routing affinity on an identical prefix."""
    salt = secrets.token_hex(6)
    shared = make_text(f"iso_{salt}", prefix_toks)
    msgs_1 = [{"role": "system", "content": shared}, {"role": "user", "content": "Say OK."}]
    # Prime multiple times with Token A so the prefix is firmly warm on A's chosen replica.
    a1 = stream_chat(base_url, token_a, model, msgs_1, max_tokens=12)
    a2 = stream_chat(base_url, token_a, model, msgs_1 + [{"role": "assistant", "content": "OK"}, {"role": "user", "content": "Again."}], max_tokens=12)
    # Now send identical prefix as Token B several times to observe routing affinity & overlap.
    b_runs = []
    for i in range(4):
        msgs_b = [{"role": "system", "content": shared}, {"role": "user", "content": f"Tenant B probe {i}"}]
        b_runs.append(stream_chat(base_url, token_b, model, msgs_b, max_tokens=12))
    # Follow-up for Token B reusing its own prefix.
    b_followup = stream_chat(
        base_url,
        token_b,
        model,
        [{"role": "system", "content": shared}, {"role": "user", "content": "Tenant B probe 0"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "Followup."}],
        max_tokens=12,
    )
    b_upstreams = [r["upstream"] for r in b_runs]
    return {
        "salt": salt,
        "a1_upstream": a1["upstream"],
        "a1_ttft_ms": a1["ttft_ms"],
        "a2_upstream": a2["upstream"],
        "a2_cached": a2["cached_tokens"],
        "b_upstreams": b_upstreams,
        "b_first_ttft_ms": b_runs[0]["ttft_ms"],
        "b_first_cached": b_runs[0]["cached_tokens"],
        "b_followup_upstream": b_followup["upstream"],
        "b_followup_cached": b_followup["cached_tokens"],
        "b_followup_prompt": b_followup["prompt_tokens"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--metrics-url", required=True)
    p.add_argument("--token", default=os.environ.get("BENCH_TOKEN", ""))
    p.add_argument("--token-b", default=os.environ.get("BENCH_TOKEN_B", ""))
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--mode", choices=["hotspot", "isolation", "features"], required=True)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--shared-tokens", type=int, default=14000)
    p.add_argument("--tail-tokens", type=int, default=10000)
    p.add_argument("--max-tokens", type=int, default=48)
    args = p.parse_args()

    if args.mode == "hotspot":
        res = run_hotspot_burst(
            args.base_url, args.token, args.model,
            args.concurrency, args.shared_tokens, args.tail_tokens, args.max_tokens,
        )
        m = fetch_metrics(args.metrics_url)
        sat_lines = [l for l in m.splitlines() if l.startswith("ramjet_route_saturation_total") or l.startswith("ramjet_route_decisions_total")]
        res["metrics_excerpt"] = sat_lines
        print(json.dumps(res, indent=2, sort_keys=True))
    elif args.mode == "isolation":
        if not args.token_b or args.token_b == args.token:
            p.error("--mode isolation requires a distinct --token-b (or BENCH_TOKEN_B)")
        res = run_tenant_isolation(args.base_url, args.token, args.token_b, args.model, args.shared_tokens)
        m = fetch_metrics(args.metrics_url)
        iso_lines = [l for l in m.splitlines() if l.startswith("ramjet_cache_isolation_requests_total") or l.startswith("ramjet_route_decisions_total")]
        res["metrics_excerpt"] = iso_lines
        print(json.dumps(res, indent=2, sort_keys=True))
    elif args.mode == "features":
        salt = secrets.token_hex(6)
        # 6 requests to exercise adaptive latency model, compaction switch, and shadow eval.
        runs = []
        prefix = make_text(f"feat_{salt}", 2000)
        for i in range(4):
            r = stream_chat(
                args.base_url,
                args.token,
                args.model,
                [{"role": "system", "content": prefix}, {"role": "user", "content": f"Turn {i}: reply with one word."}],
                max_tokens=16,
            )
            runs.append(r)
        time.sleep(2.5)
        m = fetch_metrics(args.metrics_url)
        interesting = [
            l for l in m.splitlines()
            if not l.startswith("#") and any(
                l.startswith(pfx) for pfx in (
                    "ramjet_route_adaptive_cost_total",
                    "ramjet_upstream_probe_rtt_seconds",
                    "ramjet_upstream_marginal_cost_seconds",
                    "ramjet_upstream_ewma_error_rate",
                    "ramjet_shadow_eval_total",
                    "ramjet_shadow_eval_ttft_seconds_count",
                    "ramjet_model_compaction_routes_total",
                    "ramjet_route_p2c_total",
                    "ramjet_upstream_prefill_tokens_inflight",
                )
            )
        ]
        series = None
        try:
            series = fetch_json(f"{args.metrics_url.rstrip('/')}/api/series?range=300")
        except Exception as e:
            series = {"error": str(e)}
        samples = (series or {}).get("samples") or []
        latest_sample = samples[-1] if samples else None
        print(json.dumps({
            "salt": salt,
            "runs": runs,
            "metrics": interesting,
            "machineview_latest_serving": (latest_sample or {}).get("serving"),
            "machineview_latest_host_disk_write_bps": ((latest_sample or {}).get("host") or {}).get("disk_write_bps"),
        }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
