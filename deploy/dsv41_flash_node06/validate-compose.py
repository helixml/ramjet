#!/usr/bin/env python3
"""Fail-closed semantic validation for the node06 DeepSeek-V4.1-Flash-1214 NVMe-Engram stack."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent
COMPOSE = ROOT / "docker-compose.yaml"
EXPECTED_IMAGE = (
    "sha256:"
    "970d636e27a7b0fbfbb3f373bbb5115823bef9a0b70c6293702deefb0dfd8b88"
)
SHA256_IMAGE_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
EXPECTED_MODEL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
EXPECTED_RUNTIME_REPO = "helixml/deepseek-v4.1-flash-1214-rust-blackwell"
EXPECTED_RUNTIME_REV = "5be6b23484e162c6490cc664f32717a88909610a"
EXPECTED_BASE_IMAGE = (
    "nvidia/cuda:13.2.0-runtime-ubuntu24.04@sha256:"
    "7fada70c5ed1b85cb3c15b53f51300fdacff1c31466a20e4f2b29ad952fd63a2"
)
SERVICE = "dsv41-flash-nvme"
EXPECTED_PORT = "8020"
EXPECTED_DEVICES = ["0", "1", "2", "3"]
EXPECTED_MODEL_DIR = "/prod/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"
EXPECTED_ENGRAM_DIR = "/var/lib/engram-nvme"
EXPECTED_KVPARK_DIR = "/var/lib/kvpark-sage"


def fail(message: str) -> None:
    raise ValueError(message)


def render() -> dict:
    rendered = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(rendered.stdout)


def validate(config: dict) -> None:
    if config.get("name") != "dsv41_flash_node06":
        fail("unexpected Compose project name")
    services = config.get("services", {})
    if set(services) != {SERVICE}:
        fail("the file must define exactly the reviewed DeepSeek-V4.1-Flash-1214 engine")

    if not SHA256_IMAGE_RE.fullmatch(EXPECTED_IMAGE):
        fail("EXPECTED_IMAGE must carry a valid 64-hex sha256 digest")
    service = services[SERVICE]
    image = service.get("image") or ""
    if not SHA256_IMAGE_RE.fullmatch(image) or image != EXPECTED_IMAGE:
        fail("engine image is not the reviewed immutable local image digest")
    if service.get("pull_policy") != "never":
        fail("engine must use pull_policy: never for the local SM120 image")
    if service.get("working_dir") != "/app":
        fail("engine working_dir must be /app so models/deepseek-4.1-flash-1214 resolves")
    if service.get("restart") != "unless-stopped":
        fail("engine must restart after a host reboot (restart: unless-stopped)")
    if service.get("init") is not True:
        fail("engine must run with init: true for signal handling")
    if service.get("ipc") != "host":
        fail("4-GPU engine must use host IPC")
    if service.get("stop_grace_period") not in ("120s", "2m0s"):
        fail("engine must keep stop_grace_period: 120s")
    if service.get("cpuset") != "0-11,24-35":
        fail("engine must remain NUMA-local to GPUs 0-3 (cpuset 0-11,24-35)")

    labels = service.get("labels", {})
    expected_labels = {
        "ai.ramjet.model.repository": EXPECTED_MODEL_REPO,
        "ai.ramjet.runtime.repository": EXPECTED_RUNTIME_REPO,
        "ai.ramjet.runtime.revision": EXPECTED_RUNTIME_REV,
        "ai.ramjet.runtime.pr": "pull/2",
        "ai.ramjet.runtime.base-image": EXPECTED_BASE_IMAGE,
    }
    for key, value in expected_labels.items():
        if labels.get(key) != value:
            fail(f"{SERVICE} label {key} must be {value!r}")

    env = service.get("environment", {})
    expected_env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "RUST_LOG": "info",
        "SAGE_ENGRAM_NVME_PACK": "/engram/engram_v1.pack",
        "SAGE_ENGRAM_WARM_SNAPSHOT": "/engram/engram_hot.warm",
        "SAGE_ENGRAM_ODIRECT": "1",
        "SAGE_ENGRAM_CACHE_GIB": "32",
        "SAGE_ENGRAM_STATS": "1",
        "SAGE_STEP_PROFILE": "1",
        "SAGE_KVPARK_ODIRECT": "1",
    }
    for key, value in expected_env.items():
        if env.get(key) != value:
            fail(f"{SERVICE} must set {key}={value}")

    ports = service.get("ports", [])
    if len(ports) != 1:
        fail(f"{SERVICE} must publish exactly one loopback port")
    port = ports[0]
    if (
        port.get("host_ip") != "127.0.0.1"
        or str(port.get("published")) != EXPECTED_PORT
        or int(port.get("target", 0)) != 8020
    ):
        fail(f"{SERVICE} must bind 127.0.0.1:{EXPECTED_PORT}->8020")

    volumes = {v.get("target"): v for v in service.get("volumes", [])}
    model_vol = volumes.get("/checkpoints/deepseek-4.1-flash-1214")
    if (
        not model_vol
        or model_vol.get("source") != EXPECTED_MODEL_DIR
        or model_vol.get("read_only") is not True
    ):
        fail(f"{SERVICE} must mount {EXPECTED_MODEL_DIR} read-only")
    engram_vol = volumes.get("/engram")
    if not engram_vol or engram_vol.get("source") != EXPECTED_ENGRAM_DIR or engram_vol.get("read_only"):
        fail(f"{SERVICE} must mount {EXPECTED_ENGRAM_DIR} read-write for warm snapshots")
    kvpark_vol = volumes.get("/var/lib/kvpark-sage")
    if not kvpark_vol or kvpark_vol.get("source") != EXPECTED_KVPARK_DIR or kvpark_vol.get("read_only"):
        fail(f"{SERVICE} must mount {EXPECTED_KVPARK_DIR} read-write")

    devices = (
        service.get("deploy", {})
        .get("resources", {})
        .get("reservations", {})
        .get("devices", [])
    )
    if (
        len(devices) != 1
        or devices[0].get("device_ids") != EXPECTED_DEVICES
        or devices[0].get("capabilities") != ["gpu"]
    ):
        fail(f"{SERVICE} must reserve exactly GPUs {EXPECTED_DEVICES}")

    cmd = " ".join(service.get("command") or [])
    if "--port 8020" not in cmd or "--max-num-seqs 256" not in cmd:
        fail(f"{SERVICE} command must invoke ds serve on port 8020 with --max-num-seqs 256")


def main() -> int:
    try:
        validate(render())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
        print(f"dsv41_flash_node06 compose validation failed: {error}", file=sys.stderr)
        return 1
    print("dsv41_flash_node06 compose validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
