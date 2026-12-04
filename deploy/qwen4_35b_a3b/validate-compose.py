#!/usr/bin/env python3
"""Fail-closed semantic validation for the node06 Qwen4-35B-A3B 4x TP1 stack."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent
COMPOSE = ROOT / "docker-compose.yaml"
EXPECTED_IMAGE = (
    "lmsysorg/sglang@sha256:"
    "a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"
)
SHA256_IMAGE_RE = re.compile(r"^.+@sha256:[0-9a-f]{64}$")
EXPECTED_MODEL_REPO = "RadixArk/Qwen4-35B-A3B-NVFP4"
EXPECTED_MODEL_REV = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
EXPECTED_DRAFT_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
EXPECTED_DRAFT_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
EXPECTED_ENGINES = {
    "qwen4-sg-e0": {
        "port": "8080",
        "devices": ["0"],
        "cache": "/prod/engine-cache-sglang-qwen4-e0",
    },
    "qwen4-sg-e1": {
        "port": "8081",
        "devices": ["1"],
        "cache": "/prod/engine-cache-sglang-qwen4-e1",
    },
    "qwen4-sg-e2": {
        "port": "8082",
        "devices": ["2"],
        "cache": "/prod/engine-cache-sglang-qwen4-e2",
    },
    "qwen4-sg-e3": {
        "port": "8083",
        "devices": ["3"],
        "cache": "/prod/engine-cache-sglang-qwen4-e3",
    },
}
REQUIRED_FLAGS = {
    "--served-model-name=qwen4-35b-a3b",
    "--tp=1",
    "--trust-remote-code",
    "--no-ple-offload-embedding",
    "--moe-runner-backend=flashinfer_cutlass",
    "--speculative-algorithm=DFLASH",
    "--speculative-draft-model-path=/workspace/draft",
    "--speculative-num-draft-tokens=8",
    "--speculative-draft-kv-cache-dtype=bf16",
    "--mamba-ssm-dtype=bfloat16",
    "--hybrid-cache-checkpoints-level=2",
    "--mem-fraction-static=0.85",
    "--reasoning-parser=qwen4",
    "--tool-call-parser=qwen4",
    "--enable-metrics",
    "--enable-cache-report",
}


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
    if config.get("name") != "qwen4_35b_a3b":
        fail("unexpected Compose project name")
    services = config.get("services", {})
    if set(services) != set(EXPECTED_ENGINES):
        fail("the file must define exactly the four reviewed TP1 Qwen4 replicas")

    seen_devices: set[str] = set()
    seen_caches: set[str] = set()
    if not SHA256_IMAGE_RE.fullmatch(EXPECTED_IMAGE):
        fail("EXPECTED_IMAGE must carry a valid 64-hex sha256 digest")
    for name, expected in EXPECTED_ENGINES.items():
        service = services[name]
        image = service.get("image") or ""
        if not SHA256_IMAGE_RE.fullmatch(image) or image != EXPECTED_IMAGE:
            fail(f"{name} image is not the reviewed immutable digest")
        if service.get("pull_policy") != "never":
            fail(f"{name} must use pull_policy: never")
        if service.get("restart") != "unless-stopped":
            fail(f"{name} must come back after a host reboot (restart: unless-stopped)")
        if service.get("cpuset") != "0-11,24-35":
            fail(f"{name} must remain NUMA-local to GPUs 0-3 (cpuset 0-11,24-35)")
        if "SYS_NICE" not in (service.get("cap_add") or []):
            fail(f"{name} must retain cap_add SYS_NICE")

        labels = service.get("labels", {})
        if labels.get("ai.ramjet.model.repository") != EXPECTED_MODEL_REPO:
            fail(f"{name} model repository label mismatch")
        if labels.get("ai.ramjet.model.revision") != EXPECTED_MODEL_REV:
            fail(f"{name} model revision label mismatch")
        if labels.get("ai.ramjet.draft.repository") != EXPECTED_DRAFT_REPO:
            fail(f"{name} draft repository label mismatch")
        if labels.get("ai.ramjet.draft.revision") != EXPECTED_DRAFT_REV:
            fail(f"{name} draft revision label mismatch")

        env = service.get("environment", {})
        for key, value in (
            ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "0"),
        ):
            if env.get(key) != value:
                fail(f"{name} must set {key}={value}")

        ports = service.get("ports", [])
        if (
            len(ports) != 1
            or ports[0].get("host_ip") != "127.0.0.1"
            or str(ports[0].get("published")) != expected["port"]
            or ports[0].get("target") != 8000
        ):
            fail(f"{name} API must bind only 127.0.0.1:{expected['port']}")

        devices = (
            service.get("deploy", {})
            .get("resources", {})
            .get("reservations", {})
            .get("devices", [])
        )
        if len(devices) != 1 or devices[0].get("device_ids") != expected["devices"]:
            fail(f"{name} must reserve only GPU {expected['devices']}")
        for dev in devices[0]["device_ids"]:
            if dev in seen_devices:
                fail(f"duplicate GPU reservation {dev}")
            seen_devices.add(dev)

        volumes = {v.get("target"): v for v in service.get("volumes", [])}
        model_vol = volumes.get("/workspace/model", {})
        if (
            model_vol.get("read_only") is not True
            or model_vol.get("source")
            != "/prod/models/RadixArk/Qwen4-35B-A3B-NVFP4-7d83fac3c8f0"
        ):
            fail(f"{name} model mount must be read-only pinned NVFP4 checkpoint")
        draft_vol = volumes.get("/workspace/draft", {})
        if (
            draft_vol.get("read_only") is not True
            or draft_vol.get("source")
            != "/prod/models/RadixArk/Qwen4-35B-A3B-Dflash2-cb9d9b218715"
        ):
            fail(f"{name} draft mount must be read-only pinned DFlash2 checkpoint")
        cache = volumes.get("/root/.cache", {}).get("source")
        if cache != expected["cache"] or cache in seen_caches:
            fail(f"{name} must use dedicated engine cache {expected['cache']}")
        seen_caches.add(cache)

        cmd = service.get("command", [])
        cmd_set = set(cmd)
        missing = sorted(REQUIRED_FLAGS - cmd_set)
        if missing:
            fail(f"{name} missing required serving flags: {', '.join(missing)}")
        for idx, arg in enumerate(cmd):
            if arg.startswith("--kv-cache-dtype=") and "fp4" in arg.lower():
                fail(f"{name} must not set FP4 KV cache with DFlash2")
            if arg == "--kv-cache-dtype" and idx + 1 < len(cmd) and "fp4" in cmd[idx + 1].lower():
                fail(f"{name} must not set FP4 KV cache with DFlash2")
        if any(v.get("source") == "/var/run/docker.sock" for v in service.get("volumes", [])):
            fail(f"{name} must not mount the Docker socket")


def main() -> int:
    try:
        validate(render())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
        print(f"qwen4 35b compose validation failed: {error}", file=sys.stderr)
        return 1
    print("qwen4 35b compose validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
