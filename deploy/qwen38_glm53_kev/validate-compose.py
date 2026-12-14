#!/usr/bin/env python3
"""Validate the node06 GLM deployment owned by the qwen38_glm53_kev project."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMPOSE = ROOT / "docker-compose.yaml"
RAMJET_IMAGE = "ghcr.io/helixml/ramjet:systemone-test@sha256:" + "a" * 64
IMMUTABLE_IMAGE = re.compile(r"^[a-z0-9./_-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}$")


def fail(message: str) -> None:
    raise ValueError(message)


def render() -> dict:
    environment = os.environ.copy()
    environment.update(
        {
            "LB_IMAGE": environment.get("LB_IMAGE", RAMJET_IMAGE),
            "VLLM_API_KEY": "validator-upstream-token",
            "RJ_UI_AUTH_TOKEN": "validator-ui-token",
        }
    )
    completed = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return json.loads(completed.stdout)


def validate_long_prompt_lane(environment: dict) -> None:
    """Mirror Ramjet's boot-time lane rules so a bad render fails here first."""
    raw_bytes = environment.get("RJ_ROUTE_LONG_PROMPT_BYTES")
    if raw_bytes is None or not re.fullmatch(r"[0-9]+", raw_bytes):
        fail("RJ_ROUTE_LONG_PROMPT_BYTES must be a non-negative integer (0 disables)")
    upstreams = environment.get("RJ_UPSTREAM", "").split(",")
    profiles = environment.get("RJ_UPSTREAM_APIS", "").split(",")
    lanes = [value.strip() for value in environment.get("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "").split(",")]
    if len(lanes) != len(upstreams) or any(value not in {"lane", "-"} for value in lanes):
        fail("RJ_ROUTE_LONG_PROMPT_UPSTREAMS needs exactly one lane or - per upstream")
    if "lane" not in lanes:
        fail("RJ_ROUTE_LONG_PROMPT_UPSTREAMS must name at least one lane member")
    if any(lane == "lane" and profile != "openai" for lane, profile in zip(lanes, profiles)):
        fail("long-prompt lane members must be OpenAI-profile upstreams")


def validate_long_session(environment: dict) -> None:
    """Mirror Ramjet's boot-time long-session rules."""
    raw_tokens = environment.get("RJ_ROUTE_LONG_SESSION_TOKENS")
    if raw_tokens is None or not re.fullmatch(r"[0-9]+", raw_tokens):
        fail("RJ_ROUTE_LONG_SESSION_TOKENS must be a non-negative integer (0 disables)")
    raw_capacity = environment.get("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "")
    if int(raw_tokens) == 0:
        return
    upstreams = environment.get("RJ_UPSTREAM", "").split(",")
    capacities = [value.strip() for value in raw_capacity.split(",")]
    if len(capacities) not in (1, len(upstreams)):
        fail("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS needs one value or one per upstream")
    for value in capacities:
        if value == "-":
            continue
        if not re.fullmatch(r"[0-9]+", value) or int(value) < int(raw_tokens):
            fail("long-session capacities must be integers no smaller than the threshold")


def validate(document: dict) -> None:
    if document.get("name") != "qwen38_glm53_kev":
        fail("unexpected Compose project name")
    services = document.get("services", {})
    if set(services) != {"ds4-loadbalancer"}:
        fail("deployment must own exactly Ramjet (kev-small was removed 2026-10-07)")

    lb = services["ds4-loadbalancer"]
    if not IMMUTABLE_IMAGE.fullmatch(lb.get("image", "")):
        fail("Ramjet image must be an immutable tag@sha256 reference")
    environment = lb.get("environment", {})
    expected = {
        "RJ_UPSTREAM": "http://glm53sm120-b:8000,http://glm53sm120-c:8000,"
        "http://qwen4-sg-e0:8000,http://qwen4-sg-e1:8000,"
        "http://cyber-frost-35b-a:8000,http://cyber-frost-35b-b:8000",
        "RJ_UPSTREAM_MODELS": "glm-5.3-flash,glm-5.3-flash,"
        "qwen4-35b-a3b,qwen4-35b-a3b,cyber-frost-35b,cyber-frost-35b",
        "RJ_UPSTREAM_APIS": "openai,openai,openai,openai,openai,openai",
        "RJ_MODEL_ALIASES": "glm-5.3-flash-uncensored=glm-5.3-flash",
        "RJ_ROUTE_AFFINITY_BASIS": "relative",
        "RJ_ROUTE_POLICY": "sticky_until_saturated",
        "RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS": "12000,12000,16000,16000,16000,16000",
        "RJ_ROUTE_SATURATION_MAX_TTFT_PENALTY_MS": "1000",
        "RJ_ROUTE_SATURATION_AFFINITY_THRESHOLD": "0.35",
        "RJ_ROUTE_SATURATION_BOTTLENECK": "prefill",
        "RJ_CACHE_ISOLATION": "principal",
        "RJ_CACHE_ISOLATION_INJECT_SALT": "true",
        "RJ_ROUTE_ADAPTIVE_COST_MODE": "enforce",
        "RJ_ROUTE_AFFINITY_HORIZON_MODE": "enforce",
        "RJ_ROUTE_AFFINITY_HORIZON_SOURCE": "fill",
        "RJ_ROUTE_KV_CAPACITY_TOKENS": "500000,500000,772480,772480,779328,779328",
        "RJ_ROUTE_KV_L3_CAPACITY_TOKENS": "4000000,4000000,-,-,-,-",
        "RJ_ROUTE_L3_AFFINITY_WEIGHT": "0.5",
        "RJ_UPSTREAM_WARMUP_RAMP_SECONDS": "60",
        "RJ_UPSTREAM_RANK_PROBE": "all",
        "RJ_MACHINEVIEW_UPSTREAM_GPUS": "4,5;6,7;0;1;2;3",
    }
    for key, value in expected.items():
        if environment.get(key) != value:
            fail(f"{key} must be {value!r}")
    validate_long_prompt_lane(environment)
    validate_long_session(environment)
    for key in (
        "RJ_TOKENIZER_MODE",
        "RJ_EXACT_ROUTE_MODE",
        "RJ_KV_EVENT_MODE",
        "RJ_SNAPSHOT_ROUTE_MODE",
        "RJ_IDLE_DRAIN_MODE",
    ):
        if environment.get(key) != "off":
            fail(f"{key} must remain off for the heterogeneous deployment")
    if environment.get("RJ_UPSTREAM_TOKEN") != "validator-upstream-token":
        fail("protected upstream token did not render")
    if environment.get("RJ_UI_AUTH_TOKEN") != "validator-ui-token":
        fail("protected UI token did not render")
    # Caddy no longer checks the bearer and the engines never did, so Ramjet
    # must stay the authority.
    if environment.get("RJ_API_TOKENS_MODE") != "on":
        fail("Ramjet must authenticate API requests (RJ_API_TOKENS_MODE=on)")
    if environment.get("RJ_API_STATE_DIR") != "/var/lib/ramjet-api":
        fail("API token/usage state directory changed")
    api_state = [
        volume
        for volume in lb.get("volumes", [])
        if volume.get("target") == "/var/lib/ramjet-api"
    ]
    if (
        len(api_state) != 1
        or api_state[0].get("source") != "/var/lib/ramjet-api"
        or api_state[0].get("read_only")
    ):
        fail("API token/usage state must be one writable /var/lib/ramjet-api mount")
    host_root = [
        volume for volume in lb.get("volumes", []) if volume.get("target") == "/host"
    ]
    if (
        len(host_root) != 1
        or host_root[0].get("source") != "/"
        or host_root[0].get("read_only") is not True
        or environment.get("RJ_MACHINEVIEW_HOST_ROOT") != "/host"
    ):
        fail("host telemetry needs exactly one read-only / mount at RJ_MACHINEVIEW_HOST_ROOT")
    # The LB may read GPU telemetry but must never be able to run CUDA work.
    devices = lb.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices", [])
    if len(devices) != 1 or sorted(devices[0].get("capabilities", [])) != ["utility"]:
        fail("Ramjet GPU access must be exactly the nvidia utility capability")
    if set(lb.get("networks", {})) != {
        "glm-engine",
        "qwen4-engine",
        "cyber-frost-engine",
        "kev-engine",
    }:
        fail("Ramjet external network set drift")
    cyber_frost_network = document.get("networks", {}).get("cyber-frost-engine", {})
    if (
        cyber_frost_network.get("external") is not True
        or cyber_frost_network.get("name") != "cyber_frost_35b_default"
    ):
        fail("Cyber-Frost network must be the fixed external cyber_frost_35b_default network")
    qwen4_network = document.get("networks", {}).get("qwen4-engine", {})
    if (
        qwen4_network.get("external") is not True
        or qwen4_network.get("name") != "qwen4_35b_a3b_default"
    ):
        fail("Qwen4 network must be the fixed external qwen4_35b_a3b_default network")
    kev_network = document.get("networks", {}).get("kev-engine", {})
    if (
        kev_network.get("external") is not True
        or kev_network.get("name") != "ramjet_kev_systemone"
    ):
        fail("Kev network must be the fixed external private network")
    if any(
        volume.get("source") == "/var/run/docker.sock"
        for service in services.values()
        for volume in service.get("volumes", [])
    ):
        fail("serving containers must not hold the Docker socket")


def main() -> int:
    try:
        validate(render())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
        print(f"glm compose validation failed: {error}", file=sys.stderr)
        return 1
    print("glm compose validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
