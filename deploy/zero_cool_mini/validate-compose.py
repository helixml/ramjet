#!/usr/bin/env python3
"""Fail-closed semantic validation for the node06 Zero-Cool-Mini 2x TP1 stack."""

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
    "efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de"
)
SHA256_IMAGE_RE = re.compile(r"^.+@sha256:[0-9a-f]{64}$")
EXPECTED_MODEL_REPO = "Blackfrost-Research/Zero-Cool-Mini"
EXPECTED_MODEL_REV = "0cf85ede3361856865c7cdde3da89a01adb52970"
EXPECTED_MODEL_DIR = (
    "/prod/models/Blackfrost-Research/Zero-Cool-Mini-0cf85ede3361"
)
EXPECTED_ENGINES = {
    "zero-cool-mini-a": {
        "port": "8084",
        "devices": ["2"],
        "cache": "/prod/engine-cache-sglang-zero-cool-a",
    },
    "zero-cool-mini-b": {
        "port": "8085",
        "devices": ["3"],
        "cache": "/prod/engine-cache-sglang-zero-cool-b",
    },
}
REQUIRED_FLAGS = {
    "--served-model-name=zero-cool-mini",
    "--tp=1",
    "--ep=1",
    "--trust-remote-code",
    "--attention-backend=fa4",
    "--bf16-gemm-backend=torch",
    "--dtype=bfloat16",
    "--page-size=128",
    "--speculative-algorithm=DSPARK",
    "--speculative-num-draft-tokens=8",
    "--context-length=262144",
    "--max-running-requests=64",
    "--mem-fraction-static=0.85",
    "--grammar-backend=xgrammar",
    "--enable-multimodal",
    "--reasoning-parser=inkling",
    "--tool-call-parser=inkling2",
    "--enable-metrics",
}
REQUIRED_ENV = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "SGLANG_DISABLE_CUDNN_CHECK": "1",
    "SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL": "1",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD": "1",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE": "1",
    "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS": "1",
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
    if config.get("name") != "zero_cool_mini":
        fail("unexpected Compose project name")
    services = config.get("services", {})
    if set(services) != set(EXPECTED_ENGINES):
        fail("the file must define exactly the two reviewed TP1 Zero-Cool-Mini replicas")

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
            fail(f"{name} must remain NUMA-local to GPUs 2-3 (cpuset 0-11,24-35)")
        if "SYS_NICE" not in (service.get("cap_add") or []):
            fail(f"{name} must retain cap_add SYS_NICE")

        labels = service.get("labels", {})
        if labels.get("ai.ramjet.model.repository") != EXPECTED_MODEL_REPO:
            fail(f"{name} model repository label mismatch")
        if labels.get("ai.ramjet.model.revision") != EXPECTED_MODEL_REV:
            fail(f"{name} model revision label mismatch")

        env = service.get("environment", {})
        for key, value in REQUIRED_ENV.items():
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
            or model_vol.get("source") != EXPECTED_MODEL_DIR
        ):
            fail(f"{name} model mount must be the read-only pinned Zero-Cool-Mini checkpoint")
        cache = volumes.get("/root/.cache", {}).get("source")
        if cache != expected["cache"] or cache in seen_caches:
            fail(f"{name} must use dedicated engine cache {expected['cache']}")
        seen_caches.add(cache)

        cmd = service.get("command", [])
        missing = sorted(REQUIRED_FLAGS - set(cmd))
        if missing:
            fail(f"{name} missing required serving flags: {', '.join(missing)}")
        if any(v.get("source") == "/var/run/docker.sock" for v in service.get("volumes", [])):
            fail(f"{name} must not mount the Docker socket")


def main() -> int:
    try:
        validate(render())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
        print(f"zero-cool-mini compose validation failed: {error}", file=sys.stderr)
        return 1
    print("zero-cool-mini compose validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
