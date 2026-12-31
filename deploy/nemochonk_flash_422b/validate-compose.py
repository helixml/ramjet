#!/usr/bin/env python3
"""Fail-closed semantic validation for the node06 NemoChonk-Flash-422B stack."""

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
    "92768bf60113b97f73eafba1ae995be7bf6a43e6e7d8a25f5d822051571ff109"
)
SHA256_IMAGE_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
EXPECTED_MODEL_REPO = "Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked"
EXPECTED_MODEL_REV = "8ab2dd9468352d043f3291d3dead4c53643c9bbc"
EXPECTED_MODEL_DIR = (
    "/prod/models/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked-8ab2dd94"
)
EXPECTED_RUNTIME_REPO = "shisa-ai/Mistral5-NemoChonk-Preview"
EXPECTED_RUNTIME_REV = "07d5c5cc1216c6513425024a1da11646819e3a2d"
EXPECTED_HUMMING_KERNELS = "0.1.21.post1"
EXPECTED_BASE_IMAGE = (
    "vllm/vllm-openai@sha256:"
    "375135fb0a923b3172e5a87f4d403cb5c15c3620a004426ab57b5807a4b6ccb0"
)
EXPECTED_WHEEL_COMMIT = "5443de9e975463966b139b7d0432f074b3f0cfc2"
SERVICE = "nemochonk-flash-422b"
EXPECTED_PORT = "8071"
EXPECTED_DEVICES = ["0", "1", "2", "3"]
EXPECTED_CACHE = "/prod/engine-cache-vllm-nemochonk-flash-422b-derisked-v2"
EXPECTED_QUANT_CONFIG = {
    "targets": {
        "re:.*lm_head$": "nvfp4_weight_only",
        r"re:.*self_attn\.wqkv_gate$": "mxfp4",
        r"re:.*\.mlp\.w[12]$": "nvfp4_weight_only",
        r"re:.*shared_experts\.w2$": "nvfp4_weight_only",
    }
}
EXPECTED_SPEC_CONFIG = {
    "method": "mtp",
    "num_speculative_tokens": 3,
    "num_speculative_tokens_per_batch_size": [[1, 4, 3], [5, 64, 2]],
}
EXPECTED_COMPILATION_CONFIG = {
    "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 32, 64],
    "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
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


def option_value(command: list[str], name: str) -> str | None:
    for index, argument in enumerate(command):
        if argument == name:
            if index + 1 >= len(command):
                return None
            return command[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def validate(config: dict) -> None:
    if config.get("name") != "nemochonk_flash_422b":
        fail("unexpected Compose project name")
    services = config.get("services", {})
    if set(services) != {SERVICE}:
        fail("the file must define exactly the reviewed Flash-422B TP4 engine")

    if not SHA256_IMAGE_RE.fullmatch(EXPECTED_IMAGE):
        fail("EXPECTED_IMAGE must carry a valid 64-hex sha256 digest")
    service = services[SERVICE]
    image = service.get("image") or ""
    if not SHA256_IMAGE_RE.fullmatch(image) or image != EXPECTED_IMAGE:
        fail("engine image is not the reviewed immutable local image digest")
    if service.get("pull_policy") != "never":
        fail("engine must use pull_policy: never for the local SM120 image")
    if service.get("entrypoint") != ["vllm", "serve"]:
        fail("engine entrypoint must be vllm serve")
    if service.get("restart") != "unless-stopped":
        fail("engine must restart after a host reboot (restart: unless-stopped)")
    if service.get("init") is not True:
        fail("engine must run with init: true for signal handling")
    if service.get("ipc") != "host":
        fail("TP4 engine must use host IPC for vLLM/NCCL worker transport")
    if service.get("stop_grace_period") not in ("120s", "2m0s"):
        fail("engine must keep stop_grace_period: 120s")
    if service.get("cpuset") != "0-11,24-35":
        fail("engine must remain NUMA-local to GPUs 0-3 (cpuset 0-11,24-35)")

    labels = service.get("labels", {})
    expected_labels = {
        "ai.ramjet.model.repository": EXPECTED_MODEL_REPO,
        "ai.ramjet.model.revision": EXPECTED_MODEL_REV,
        "ai.ramjet.runtime.repository": EXPECTED_RUNTIME_REPO,
        "ai.ramjet.runtime.revision": EXPECTED_RUNTIME_REV,
        "ai.ramjet.runtime.humming-kernels": EXPECTED_HUMMING_KERNELS,
        "ai.ramjet.runtime.base-image": EXPECTED_BASE_IMAGE,
        "ai.ramjet.runtime.precompiled-wheel-commit": EXPECTED_WHEEL_COMMIT,
    }
    for key, value in expected_labels.items():
        if labels.get(key) != value:
            fail(f"{SERVICE} label {key} must be {value!r}")

    env = service.get("environment", {})
    expected_env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL": "0",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "1536",
        "NCCL_P2P_LEVEL": "SYS",
        "NCCL_CUMEM_ENABLE": "1",
        "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/torchinductor",
        "TRITON_CACHE_DIR": "/root/.cache/triton",
        "CUDA_CACHE_PATH": "/root/.cache/nv/ComputeCache",
    }
    for key, value in expected_env.items():
        if env.get(key) != value:
            fail(f"{SERVICE} must set {key}={value}")

    ports = service.get("ports", [])
    if (
        len(ports) != 1
        or ports[0].get("host_ip") != "127.0.0.1"
        or str(ports[0].get("published")) != EXPECTED_PORT
        or ports[0].get("target") != 8000
    ):
        fail(f"{SERVICE} API must bind only 127.0.0.1:{EXPECTED_PORT}")

    devices = (
        service.get("deploy", {})
        .get("resources", {})
        .get("reservations", {})
        .get("devices", [])
    )
    if len(devices) != 1 or devices[0].get("device_ids") != EXPECTED_DEVICES:
        fail(f"{SERVICE} must reserve exactly GPUs {','.join(EXPECTED_DEVICES)}")

    volumes = {v.get("target"): v for v in service.get("volumes", [])}
    model_vol = volumes.get("/models/model", {})
    if (
        model_vol.get("read_only") is not True
        or model_vol.get("source") != EXPECTED_MODEL_DIR
    ):
        fail(f"{SERVICE} model mount must be the read-only pinned Flash-422B Derisked checkpoint")
    cache_vol = volumes.get("/root/.cache", {})
    if (
        cache_vol.get("read_only") is True
        or cache_vol.get("source") != EXPECTED_CACHE
    ):
        fail(f"{SERVICE} must use dedicated writable cache {EXPECTED_CACHE}")
    if any(v.get("source") == "/var/run/docker.sock" for v in service.get("volumes", [])):
        fail(f"{SERVICE} must not mount the Docker socket")

    command = service.get("command", [])
    if not command or command[0] != "/models/model":
        fail(f"{SERVICE} command must start with the /models/model checkpoint path")
    expected_options = {
        "--served-model-name": "nemochonk-flash-422b-derisked",
        "--host": "0.0.0.0",
        "--port": "8000",
        "--tensor-parallel-size": "4",
        "--tokenizer-mode": "mistral",
        "--config-format": "mistral",
        "--load-format": "mistral",
        "--linear-backend": "humming",
        "--reasoning-parser": "mistral",
        "--tool-call-parser": "mistral",
        "--max-model-len": "1048576",
        "--max-num-batched-tokens": "8192",
        "--max-num-seqs": "64",
    }
    for name, value in expected_options.items():
        actual = option_value(command, name)
        if actual != value:
            fail(f"{SERVICE} option {name} must be {value!r}, got {actual!r}")

    for option, expected_json in (
        ("--quantization-config", EXPECTED_QUANT_CONFIG),
        ("--speculative-config", EXPECTED_SPEC_CONFIG),
        ("--compilation-config", EXPECTED_COMPILATION_CONFIG),
    ):
        raw = option_value(command, option)
        if raw is None:
            fail(f"{SERVICE} missing required option {option}")
        # docker compose config --format json re-escapes literal '$' as '$$'
        # for round-tripping; normalize before validating JSON payload.
        parsed = json.loads(raw.replace("$$", "$"))
        if parsed != expected_json:
            fail(f"{SERVICE} option {option} must be {expected_json!r}, got {parsed!r}")

    if option_value(command, "--gpu-memory-utilization") is not None:
        fail(f"{SERVICE} must leave gpu_memory_utilization unset for the extensible KV cache")
    for flag in (
        "--enable-auto-tool-choice",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--enable-prompt-tokens-details",
    ):
        if flag not in command:
            fail(f"{SERVICE} missing required flag {flag}")


def main() -> int:
    try:
        validate(render())
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as error:
        print(f"nemochonk flash 422b compose validation failed: {error}", file=sys.stderr)
        return 1
    print("nemochonk flash 422b compose validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
